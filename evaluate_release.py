"""One-time, no-training evaluation of a frozen selected adapter on all supported test rows."""

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import signal
import time

from PIL import Image

from condition_inference import ConditionPredictor, adapter_fingerprint
from finetune_conditions import read_rows, score
from finetune_crops import load_image, REVISION
from normalize import normalize_image
from experiment_tracking import log_environment, setup_tracking
import mlflow


HERE = Path(__file__).parent


def select_test_rows(rows, training_subsets, labels):
    selected = sorted((row for row in rows if row["status"] == "kept" and row["split"] == "test" and row["label"] in labels),
                      key=lambda row: (row["label"], row["path"]))
    if set(row["label"] for row in selected) != set(labels):
        raise ValueError("Missing supported test classes")
    if len({row["sha256"] for row in selected}) != len(selected):
        raise ValueError("Repeated test image hashes")
    prior = training_subsets["train"] + training_subsets["val"]
    for key in ("sha256", "group"):
        if {row[key] for row in selected} & {row[key] for row in prior}:
            raise ValueError(f"Test overlaps training/selection {key}")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("adapter", "manifest", "images", "report", "release"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--selection", type=Path, default=HERE / "reports/condition-search-001.json")
    parser.add_argument("--tracking-dir", type=Path, default=Path.home() / "croplens-mlflow")
    args = parser.parse_args()
    if args.report.exists() or args.release.exists() or not args.report.parent.is_dir() or not args.release.parent.is_dir():
        parser.error("Report/release must be new and their parent directories must exist")
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    if selection["status"] != "complete" or args.adapter.resolve() != (HERE / selection["best"]["adapter"]).resolve():
        parser.error("Adapter must match the completed selection decision")
    config = json.loads((args.adapter / "condition-pilot.json").read_text(encoding="utf-8"))
    adapter_config = json.loads((args.adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if adapter_config["revision"] != REVISION:
        parser.error("Unexpected base model revision")
    subset_file = args.adapter.parent / "subsets.json"
    subsets = json.loads(subset_file.read_text(encoding="utf-8"))
    rows = select_test_rows(read_rows(args.manifest), subsets, config["classes"])
    fingerprint = adapter_fingerprint(args.adapter)
    release = {"release_id": "condition-release-001", "adapter": selection["best"]["adapter"],
               "selected_mlflow_run_id": selection["best"]["mlflow_run_id"], "base_revision": REVISION,
               "config": config, "adapter_sha256": fingerprint,
               "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
               "selection_sha256": hashlib.sha256(args.selection.read_bytes()).hexdigest(),
               "training_subsets_sha256": hashlib.sha256(subset_file.read_bytes()).hexdigest()}
    with args.release.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(release, indent=2) + "\n")
    started = time.monotonic()
    report = {"status": "running", "release": release, "test_count": len(rows),
              "per_class_support": dict(Counter(row["label"] for row in rows)),
              "note": "Existing source-project holdout; not independent field data. No optimization or model reselection."}

    def save():
        report["elapsed_seconds"] = round(time.monotonic() - started, 3)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    def stop(signum, frame):
        raise TimeoutError("Release evaluation deadline reached")

    signal.signal(signal.SIGTERM, stop)
    save()
    setup_tracking(args.tracking_dir)
    with mlflow.start_run(run_name="heldout-condition-release-001") as run:
        report["mlflow_run_id"] = run.info.run_id
        mlflow.set_tags({"role": "final_test", "selected_run_id": release["selected_mlflow_run_id"]})
        mlflow.log_dict(release, "release.json")
        log_environment()
        for file in (__file__, HERE / "condition_inference.py"):
            mlflow.log_artifact(str(file), artifact_path="source")
        try:
            images = {}
            root = args.images.resolve()
            for row in rows:
                path = (root / row["path"]).resolve()
                if not path.is_relative_to(root) or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                    raise ValueError(f"Unsafe test path or changed image: {row['path']}")
                image = load_image(path, max_side=None)
                normalized = load_image(io.BytesIO(normalize_image(image)))
                image.thumbnail((384, 384), Image.Resampling.LANCZOS)
                images[row["path"]] = {"as_is": image, "size_normalized": normalized}
            predictor = ConditionPredictor(args.adapter, fingerprint)
            print(f"FROZEN RELEASE: {len(rows)} test images across {len(config['classes'])} classes", flush=True)
            for mode in ("as_is", "size_normalized"):
                answers = []
                begin = time.monotonic()
                for index, row in enumerate(rows, 1):
                    image = images[row["path"]][mode]
                    result = predictor.predict(image)
                    answers.append({"sha256": row["sha256"], "truth": row["label"], "prediction": result["label"], "raw": result["raw"]})
                    if index % 50 == 0:
                        report[mode] = {"status": "partial", "answers": answers}
                        save()
                        print(f"{mode}: {index}/{len(rows)}", flush=True)
                metrics = score([row["label"] for row in rows], [answer["prediction"] for answer in answers], config["classes"])
                metrics.update(seconds=round(time.monotonic() - begin, 3), answers=answers)
                report[mode] = metrics
                for key in ("crop_accuracy", "joint_accuracy", "joint_macro_f1", "condition_macro_f1", "invalid_answers"):
                    mlflow.log_metric(f"test.{mode}.{key}", metrics[key])
                for label, recall in metrics["per_class_recall"].items():
                    mlflow.log_metric(f"test.{mode}.recall.{label}", recall)
                save()
                print(f"{mode}: joint_accuracy={metrics['joint_accuracy']:.4f} joint_f1={metrics['joint_macro_f1']:.4f}", flush=True)
            if adapter_fingerprint(args.adapter) != fingerprint:
                raise ValueError("Frozen adapter changed during evaluation")
            report["status"] = "complete"
            save()
            mlflow.log_dict(report, "heldout-report.json")
        except Exception as error:
            report.update(status="timed_out" if isinstance(error, TimeoutError) else "failed", error=f"{type(error).__name__}: {error}")
            save()
            mlflow.log_dict(report, "incomplete-report.json")
            raise


if __name__ == "__main__":
    main()
