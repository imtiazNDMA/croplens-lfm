"""Check that sequential live uploads match recorded predictions across all supported crops."""

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--url", default="http://localhost:9901")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Use a new output under an existing parent")
    directory = Path(__file__).parent
    subsets = json.loads((directory / "outputs/condition-supplement-001/subsets.json").read_text())
    reference = json.loads((directory / "reports/condition-supplement-001-reload.json").read_text())
    expected = {row["sha256"]: row["prediction"] for row in reference["protocols"]["original"]["answers"]}
    labels = ["cotton_healthy", "maize_healthy", "sugarcane_healthy", "wheat_healthy",
              "cotton_aphid", "maize_gray_leaf_spot", "sugarcane_red_rot", "wheat_powdery_mildew"]
    selected = [next(row for row in subsets["val"] if row["label"] == label) for label in labels]
    results = []
    for row in selected + list(reversed(selected)):
        path = (args.images / row["path"]).resolve()
        assert path.is_relative_to(args.images.resolve()), "Unsafe fixture path"
        content = path.read_bytes()
        assert hashlib.sha256(content).hexdigest() == row["sha256"], "Fixture changed"
        request = urllib.request.Request(args.url + "/predict", data=content, headers={"Content-Type": "application/octet-stream", "X-Crop": row["label"].split("_", 1)[0].capitalize()})
        with urllib.request.urlopen(request, timeout=90) as response:
            answer = json.load(response)
        result = {"truth": row["label"], "sha256": row["sha256"], "expected": expected[row["sha256"]], **answer}
        results.append(result)
        print(json.dumps(result), flush=True)
    screened = [result for result in results if result.get("status") == "screened"]
    matches = all(result["expected"] == f"{result['crop'].lower()}_{result['condition']}" for result in screened)
    crops = {result["crop"] for result in screened}
    version = reference["adapter_sha256"]["adapter_model.safetensors"][:12]
    correct_version = all(result["model_version"] == version for result in results)
    report = {"passed": matches and correct_version and len(crops) == 4, "matches_recorded_predictions": matches,
              "correct_version": correct_version, "predicted_crops": sorted(crops), "screened": len(screened), "withheld": len(results) - len(screened), "results": results}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    assert report["passed"], "Live endpoint differs from saved evaluation or collapses crop predictions"
    print(f"PASS: {len(screened)}/16 requests screened consistently across all four crops; {16-len(screened)} withheld")


if __name__ == "__main__":
    main()
