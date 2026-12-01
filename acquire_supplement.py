"""Acquire pinned, label-compatible public photos without changing the original corpus."""

import argparse
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import time
import urllib.parse
import urllib.error
import urllib.request

import numpy as np
from PIL import Image, ImageOps

from audit_dataset import image_path, read_csv, REQUIRED
from shortcut_checks import as_words

PLANTDOC_REVISION = "5467f6012d78d1c446145d5f582da6096f852ae8"
SUGARCANE_REVISION = "84bf801a687632301c4d2e85bc98544a73bba6ca"
SUGARCANE_DATASET = "Project-AgML/sugarcane_leaf_disease_classification"
SOURCES = {
    "plantdoc": {
        "revision": PLANTDOC_REVISION,
        "url": "https://github.com/pratikkayal/PlantDoc-Dataset",
        "license": "CC-BY-4.0",
        "credit": "Davinder Singh, Naman Jain, Pranjali Jain, Pratikkumar Kayal, Sudhakar Kumawat, Nipun Batra; PlantDoc (2020)",
        "label_mapping": {"Corn Gray leaf spot": "maize_gray_leaf_spot"},
        "limitation": "Internet-scraped photos; repository license does not establish item-level ownership.",
    },
    "sugarcane": {
        "revision": SUGARCANE_REVISION,
        "url": "https://data.mendeley.com/datasets/9twjtv92vk/1",
        "mirror": f"https://huggingface.co/datasets/{SUGARCANE_DATASET}",
        "license": "CC-BY-4.0",
        "credit": "Sandip Thite, Yogesh Suryawanshi, Kailas Patil, Prawit Chumchu (2023), Sugarcane Leaf Image Dataset, V1, doi:10.17632/9twjtv92vk.1; HF reformat by Project-AgML",
        "label_mapping": {"Healthy": "sugarcane_healthy"},
        "limitation": "Original has 7,134 images/12 classes; mirror has 6,748/11. Only Healthy is mapped; Viral Disease, BrownRust and Yellow Leaf are not mosaic/yellow rust.",
    },
}


def get(url):
    request = urllib.request.Request(url, headers={"User-Agent": "CropLens-research/1.0"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                content = response.read(20 * 1024 * 1024 + 1)
            if len(content) > 20 * 1024 * 1024:
                raise ValueError("Source response exceeds 20 MiB")
            return content
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def dhash(image):
    grey = np.asarray(image.convert("L").resize((17, 16), Image.Resampling.BILINEAR), dtype=np.int16)
    return np.packbits((grey[:, 1:] > grey[:, :-1]).flatten()).tobytes().hex()


def variants(image):
    return [dhash(image)] + [dhash(image.transpose(operation)) for operation in (
        Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM,
        Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270,
        Image.Transpose.TRANSPOSE, Image.Transpose.TRANSVERSE)]


def is_near(image, known, threshold=32):
    words = as_words(variants(image))
    return bool(len(known) and (np.bitwise_count(words[:, None, :] ^ known[None, :, :]).sum(axis=2) <= threshold).any())


def candidates(source):
    if source == "plantdoc":
        for split in ("train", "test"):
            folder = f"{split}/Corn Gray leaf spot"
            url = f"https://api.github.com/repos/pratikkayal/PlantDoc-Dataset/contents/{urllib.parse.quote(folder)}?ref={PLANTDOC_REVISION}"
            for item in sorted(json.loads(get(url)), key=lambda item: item["name"]):
                if item["type"] == "file":
                    try:
                        content = get(item["download_url"])
                    except urllib.error.HTTPError as error:
                        if error.code != 404:
                            raise
                        content = None
                    yield item["path"], content, "maize_gray_leaf_spot", split
    else:
        from datasets import Image as DatasetImage, load_dataset
        data = load_dataset(SUGARCANE_DATASET, revision=SUGARCANE_REVISION, split="train", streaming=True,
                            filters=[("label", "=", 5)]).cast_column("image", DatasetImage(decode=False))
        for index, row in enumerate(data):
            if row["label"] != 5:
                raise ValueError("Healthy label filter failed")
            image = row["image"]
            yield f"healthy/{index}:{image.get('path') or 'embedded'}", image["bytes"], "sugarcane_healthy", "unspecified"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", choices=tuple(SOURCES), required=True)
    parser.add_argument("--limit", type=int, default=160)
    args = parser.parse_args()
    if args.output.exists() or args.limit < 1 or not args.output.parent.is_dir():
        parser.error("Use a new output directory under an existing parent and a positive limit")
    original, _ = read_csv(args.manifest, REQUIRED)
    known = as_words([row["dhash"] for row in original])
    known_sha = {row["sha256"] for row in original}
    args.output.mkdir()
    report = {"status": "running", "source": SOURCES[args.source], "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              "policy": "Reject exact/32-bit near matches against ALL original rows and earlier accepted images, including flips/rotations. SHA-based 80/20 development split; PlantDoc original test is validation-only. No original image decoded or reassigned.",
              "changes": "EXIF orientation applied; metadata removed; RGB JPEG quality 95; original label retained only where unambiguous",
              "accepted": [], "rejected": [], "limit": args.limit}

    def save():
        report["counts"] = dict(Counter(f"{row['label']}:{row['split']}" for row in report["accepted"]))
        (args.output / "acquisition.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if report["accepted"]:
            with (args.output / "manifest.csv").open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(report["accepted"][0]))
                writer.writeheader()
                writer.writerows(report["accepted"])

    save()
    try:
        for source_id, content, label, source_split in candidates(args.source):
            if content is None:
                report["rejected"].append({"source_id": source_id, "reason": "source_http_404"})
                save()
                continue
            raw_sha = hashlib.sha256(content).hexdigest()
            try:
                with Image.open(io.BytesIO(content)) as raw:
                    if raw.width * raw.height > 25_000_000:
                        raise ValueError("image_too_large")
                    image = ImageOps.exif_transpose(raw).convert("RGB")
                    image.info.clear()
                    if min(image.size) < 128:
                        raise ValueError("image_too_small")
                if raw_sha in known_sha or is_near(image, known):
                    raise ValueError("exact_or_near_existing")
                buffer = io.BytesIO()
                image.save(buffer, "JPEG", quality=95)
                clean = buffer.getvalue()
                sha = hashlib.sha256(clean).hexdigest()
                if sha in known_sha:
                    raise ValueError("exact_cleaned_existing")
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                report["rejected"].append({"source_id": source_id, "reason": str(error)})
                save()
                continue
            relative = f"{sha}.jpg"
            image_path(args.output, relative).write_bytes(clean)
            split = "val" if source_split == "test" or int(raw_sha[:8], 16) % 5 == 0 else "train"
            row = dict(path=relative, label=label, crop=label.split("_", 1)[0].capitalize(), category="healthy" if label.endswith("healthy") else "disease",
                       sha256=sha, raw_sha256=raw_sha, dhash=dhash(image), group=f"{args.source}:{raw_sha}", status="kept", split=split,
                       source=args.source, source_id=source_id, source_split=source_split,
                       revision=SOURCES[args.source]["revision"], license=SOURCES[args.source]["license"], credit=SOURCES[args.source]["credit"])
            report["accepted"].append(row)
            known = np.vstack([known, as_words([row["dhash"]])])
            known_sha.update((sha, raw_sha))
            save()
            print(f"{args.source}: {len(report['accepted'])} accepted, {len(report['rejected'])} excluded", flush=True)
            if len(report["accepted"]) >= args.limit:
                break
        report["status"] = "complete"
        save()
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        save()
        raise


if __name__ == "__main__":
    main()
