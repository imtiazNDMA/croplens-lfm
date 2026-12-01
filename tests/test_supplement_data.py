import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image

from acquire_supplement import dhash
from supplement_data import load_supplements


class SupplementDataTests(unittest.TestCase):
    def fixture(self, root):
        rows = []
        for index, split in enumerate(("train", "val")):
            image = Image.fromarray(np.random.default_rng(index).integers(0, 256, (224, 224, 3), dtype=np.uint8))
            file = root / f"{split}.jpg"
            image.save(file)
            with Image.open(file) as decoded:
                fingerprint = dhash(decoded)
            rows.append(dict(path=file.name, label="sugarcane_healthy", crop="Sugarcane", category="healthy",
                             sha256=hashlib.sha256(file.read_bytes()).hexdigest(), dhash=fingerprint,
                             group=split, status="kept", split=split, license="CC-BY-4.0", credit="Authors", source_id=split))
        manifest = root / "manifest.csv"
        with manifest.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (root / "acquisition.json").write_text(json.dumps({"status": "complete", "accepted": rows}))
        return manifest, rows

    def test_load_separates_holdout_and_verifies_images(self):
        with tempfile.TemporaryDirectory() as temporary:
            manifest, rows = self.fixture(Path(temporary))
            selected, files, fingerprints = load_supplements([manifest], [], ["sugarcane_healthy"])
            self.assertEqual([len(selected[key]) for key in ("train", "val")], [1, 1])
            self.assertEqual(len(files), 2)
            self.assertEqual(len(fingerprints), 1)
            with self.assertRaisesRegex(ValueError, "hash mismatch or original overlap"):
                load_supplements([manifest], [rows[0]], ["sugarcane_healthy"])
            (manifest.parent / "val.jpg").write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                load_supplements([manifest], [], ["sugarcane_healthy"])

    def test_unapproved_labels_and_changed_assignments_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            manifest, rows = self.fixture(Path(temporary))
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                load_supplements([manifest], [], ["maize_healthy"])
            report = manifest.with_name("acquisition.json")
            rows[1]["split"] = "train"
            report.write_text(json.dumps({"status": "complete", "accepted": rows}))
            with self.assertRaisesRegex(ValueError, "differs from completed acquisition"):
                load_supplements([manifest], [], ["sugarcane_healthy"])


if __name__ == "__main__":
    unittest.main()
