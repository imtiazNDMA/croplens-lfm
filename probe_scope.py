"""Live regression: unsupported rice and a nonplant image must not receive condition predictions."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import urllib.request

from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--url", default="http://localhost:9901")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Use a new output under an existing parent")
    with args.manifest.open(encoding="utf-8") as stream:
        rice = sorted((row for row in csv.DictReader(stream) if row["crop"] == "Rice" and row["split"] == "val" and row["status"] == "kept"), key=lambda row: row["sha256"])[:3]
    cases = []
    for row in rice:
        file = (args.images / row["path"]).resolve()
        assert file.is_relative_to(args.images.resolve())
        content = file.read_bytes()
        assert hashlib.sha256(content).hexdigest() == row["sha256"]
        cases.append((row["sha256"], "unsupported-crop", content))
    assert len(rice) == 3
    image = Image.new("RGB", (384, 384), "white")
    drawing = ImageDraw.Draw(image)
    drawing.rectangle((64, 64, 320, 320), fill="blue")
    drawing.text((100, 180), "TEST SQUARE", fill="white")
    stream = io.BytesIO()
    image.save(stream, "PNG")
    cases.append(("generated-blue-square", "not-a-plant", stream.getvalue()))
    results = []
    for identity, expected, content in cases:
        request = urllib.request.Request(args.url + "/predict", data=content, headers={"Content-Type": "application/octet-stream"})
        with urllib.request.urlopen(request, timeout=120) as response:
            result = json.load(response)
        allowed = {"unsupported-crop", "crop-unclear", "crop-confirmation-required", "poor-photo"} if expected == "unsupported-crop" else {expected}
        passed = result.get("status") in allowed and result.get("condition") is None
        results.append(dict(id=identity, expected=expected, passed=passed, result=result))
        print(json.dumps(results[-1]), flush=True)
        if expected == "unsupported-crop":
            confirmed = urllib.request.Request(args.url + "/predict", data=content, headers={"Content-Type": "application/octet-stream", "X-Crop": "Rice"})
            with urllib.request.urlopen(confirmed, timeout=120) as response:
                selected = json.load(response)
            results.append(dict(id=identity, selected_crop="Rice", expected="unsupported-crop", passed=selected.get("status") == "unsupported-crop" and selected.get("condition") is None, result=selected))
    report = {"passed": all(row["passed"] for row in results), "cases": results}
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    assert report["passed"], "Unsupported/nonplant uploads received forced predictions or incorrect rejection reasons"


if __name__ == "__main__":
    main()
