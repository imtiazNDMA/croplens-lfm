"""Verify supplemental manifests and keep their development holdouts out of training."""

import hashlib
import json

import numpy as np
from PIL import Image

from acquire_supplement import is_near
from audit_dataset import image_path, read_csv, REQUIRED
from shortcut_checks import as_words


def load_supplements(paths, original, labels):
    known = as_words([row["dhash"] for row in original])
    shas = {row["sha256"] for row in original}
    selected = {"train": [], "val": []}
    files, fingerprints = {}, {}
    for manifest in paths:
        acquisition = json.loads(manifest.with_name("acquisition.json").read_text(encoding="utf-8"))
        rows, _ = read_csv(manifest, REQUIRED)
        if acquisition["status"] != "complete" or rows != acquisition["accepted"]:
            raise ValueError("Supplement differs from completed acquisition")
        fingerprints[str(manifest)] = hashlib.sha256(manifest.read_bytes()).hexdigest()
        for row in rows:
            if row["label"] not in labels or row["split"] not in selected or row["status"] != "kept":
                raise ValueError("Unsupported supplemental label or split")
            if row["license"] != "CC-BY-4.0" or not row["credit"] or not row["source_id"]:
                raise ValueError("Missing supplemental provenance")
            file = image_path(manifest.parent, row["path"])
            if hashlib.sha256(file.read_bytes()).hexdigest() != row["sha256"] or row["sha256"] in shas:
                raise ValueError("Supplemental image hash mismatch or original overlap")
            with Image.open(file) as image:
                if is_near(image, known):
                    raise ValueError("Supplemental near-copy overlaps original or another supplement")
            key = f"supplement/{manifest.parent.name}/{row['path']}"
            files[key] = file
            selected[row["split"]].append({**row, "path": key})
            known = np.vstack([known, as_words([row["dhash"]])])
            shas.add(row["sha256"])
    if not selected["train"] or not selected["val"]:
        raise ValueError("Supplement requires both training and validation images")
    return selected, files, fingerprints
