"""Recompute matched metrics and record the predeclared supplemental-run decision."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from condition_inference import adapter_fingerprint
from finetune_conditions import parse_answer, score


def verify_protocol(before, after, labels):
    gold = [(row["sha256"], row["truth"]) for row in before["answers"]]
    if not gold or len({sha for sha, _ in gold}) != len(gold):
        raise ValueError("Empty or repeated validation images")
    if gold != [(row["sha256"], row["truth"]) for row in after["answers"]]:
        raise ValueError("Before/after validation changed")
    for result in (before, after):
        predictions = [parse_answer(row["raw"], labels) for row in result["answers"]]
        if predictions != [row["prediction"] for row in result["answers"]]:
            raise ValueError("Prediction disagrees with raw answer")
        recomputed = score([label for _, label in gold], predictions, labels)
        for key in ("joint_accuracy", "joint_macro_f1", "crop_accuracy", "condition_macro_f1", "invalid_answers"):
            if abs(recomputed[key] - result[key]) > 1e-9:
                raise ValueError(f"Metric mismatch: {key}")
    return {"images": len(gold), "before_accuracy": before["joint_accuracy"], "after_accuracy": after["joint_accuracy"],
            "before_macro_f1": before["joint_macro_f1"], "after_macro_f1": after["joint_macro_f1"],
            "before_invalid": before["invalid_answers"], "after_invalid": after["invalid_answers"],
            "corrected": sum(a["prediction"] != a["truth"] and b["prediction"] == b["truth"] for a, b in zip(before["answers"], after["answers"])),
            "regressed": sum(a["prediction"] == a["truth"] and b["prediction"] != b["truth"] for a, b in zip(before["answers"], after["answers"]))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--policy", type=Path, default=Path("configs/supplement-selection-001.json"))
    parser.add_argument("--adapter", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Output must be new with an existing parent")
    report = json.loads(args.report.read_text())
    policy = json.loads(args.policy.read_text())
    if report["status"] != "complete" or report["completed_steps"] != report["config"]["steps"]:
        raise ValueError("Incomplete training run")
    initial = adapter_fingerprint(Path(policy["initial_adapter"]))
    candidate = adapter_fingerprint(args.adapter)
    if initial != report["initial_adapter_sha256"] or initial["adapter_model.safetensors"] == candidate["adapter_model.safetensors"]:
        raise ValueError("Parent changed or adapter weights did not update")
    metrics = {protocol: verify_protocol(report["before_protocols"][protocol], report["finetuned_protocols"][protocol], report["config"]["classes"])
               for protocol in ("original", "normalized", "external")}
    deltas = [metrics[protocol][f"after_{metric}"] - metrics[protocol][f"before_{metric}"]
              for protocol, metric in (("original", "macro_f1"), ("normalized", "macro_f1"), ("external", "accuracy"))]
    rules = policy["promotion"]
    thresholds = [rules[key] for key in ("original_joint_macro_f1_min_delta", "normalized_joint_macro_f1_min_delta", "external_joint_accuracy_min_delta")]
    keep = all(delta >= threshold for delta, threshold in zip(deltas, thresholds))
    if rules["require_strict_improvement_in_at_least_one_protocol"]:
        keep = keep and any(delta > 0 for delta in deltas)
    subsets = json.loads((args.adapter.parent / "subsets.json").read_text())
    summary = {"status": "complete", "decision": "keep_development_candidate" if keep else "retain_parent",
               "deployed": False, "adapter": args.adapter.as_posix(), "adapter_sha256": candidate,
               "report_sha256": hashlib.sha256(args.report.read_bytes()).hexdigest(),
               "policy_sha256": hashlib.sha256(args.policy.read_bytes()).hexdigest(),
               "policy": policy, "metrics": metrics,
               "actual_counts": {split: dict(Counter(row["label"] for row in rows)) for split, rows in subsets.items()},
               "mlflow_run_id": report["mlflow_run_id"], "training_seconds": report["training_seconds"],
               "elapsed_seconds": report["elapsed_seconds"], "peak_allocated_gib": report["peak_allocated_gib"]}
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decision": summary["decision"], "metrics": metrics}, indent=2))


if __name__ == "__main__":
    main()
