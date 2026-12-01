"""Independently score the saved supplemental adapter on development validation only."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import time

from PIL import Image
from condition_inference import ConditionPredictor, adapter_fingerprint
from audit_dataset import image_path
from finetune_conditions import score
from finetune_crops import load_image
from normalize import normalize_image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Use a new output with an existing parent")
    reference = json.loads(args.report.read_text())
    if reference["status"] != "complete":
        raise ValueError("Training report is incomplete")
    subsets = json.loads((args.adapter.parent / "subsets.json").read_text())
    supplement_roots = {Path(path).parent.name: Path(path).parent for path in reference["supplement_hashes"]}
    fingerprint = adapter_fingerprint(args.adapter)
    started = time.monotonic()
    predictor = ConditionPredictor(args.adapter, fingerprint)
    report = {"status": "running", "adapter_sha256": fingerprint,
              "training_report_sha256": hashlib.sha256(args.report.read_bytes()).hexdigest(), "protocols": {}}
    for protocol, rows in (("original", subsets["val"]), ("normalized", subsets["val"]), ("external", subsets["external_val"])):
        expected = reference["finetuned_protocols"][protocol]["answers"]
        assert [(r["sha256"], r["label"]) for r in rows] == [(r["sha256"], r["truth"]) for r in expected]
        answers = []
        for index, row in enumerate(rows, 1):
            if protocol == "external":
                prefix, source, relative = row["path"].split("/", 2)
                assert prefix == "supplement"
                path = image_path(supplement_roots[source], relative)
            else:
                path = image_path(args.images, row["path"])
            assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"], "Image changed"
            image = load_image(path, max_side=None)
            if protocol == "normalized":
                image = load_image(io.BytesIO(normalize_image(image)))
            else:
                image.thumbnail((384, 384), Image.Resampling.LANCZOS)
            prediction = predictor.predict(image)
            answers.append(dict(sha256=row["sha256"], truth=row["label"], prediction=prediction["label"], raw=prediction["raw"]))
            if index % 80 == 0:
                print(f"reload/{protocol}: {index}/{len(rows)}", flush=True)
        metrics = score([r["truth"] for r in answers], [r["prediction"] for r in answers], predictor.labels)
        metrics.update(answers=answers, prediction_changes=sum(a["prediction"] != b["prediction"] for a, b in zip(answers, expected)))
        report["protocols"][protocol] = metrics
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(f"reload/{protocol}: accuracy={metrics['joint_accuracy']:.6f}, prediction_changes={metrics['prediction_changes']}", flush=True)
    assert adapter_fingerprint(args.adapter) == fingerprint, "Adapter changed"
    report.update(status="complete", elapsed_seconds=round(time.monotonic() - started, 3))
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
