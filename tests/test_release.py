from pathlib import Path
import tempfile
import unittest

from condition_inference import adapter_fingerprint
from evaluate_release import select_test_rows


class ReleaseTests(unittest.TestCase):
    def rows(self):
        return [dict(status="kept", split=split, label=label, path=f"{split}/{label}",
                     sha256=f"{split}/{label}", group=f"{split}/{label}")
                for split in ("train", "val", "test") for label in ("maize_healthy", "maize_common_rust")]

    def test_all_supported_test_images_are_selected_and_other_splits_excluded(self):
        rows = self.rows()
        selected = select_test_rows(rows, {"train": rows[:2], "val": rows[2:4]}, ["maize_healthy", "maize_common_rust"])
        self.assertEqual(len(selected), 2)
        self.assertTrue(all(row["split"] == "test" for row in selected))

    def test_missing_classes_duplicates_and_training_overlap_fail(self):
        rows = self.rows()
        subsets = {"train": rows[:2], "val": rows[2:4]}
        with self.assertRaises(ValueError):
            select_test_rows(rows[:-1], subsets, ["maize_healthy", "maize_common_rust"])
        rows[-1]["sha256"] = rows[-2]["sha256"]
        with self.assertRaises(ValueError):
            select_test_rows(rows, subsets, ["maize_healthy", "maize_common_rust"])
        rows = self.rows()
        rows[-1]["group"] = rows[0]["group"]
        with self.assertRaises(ValueError):
            select_test_rows(rows, subsets, ["maize_healthy", "maize_common_rust"])

    def test_artifact_changes_change_fingerprint_and_missing_files_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(ValueError):
                adapter_fingerprint(root)
            for name in ("adapter_model.safetensors", "adapter_config.json", "condition-pilot.json", "processor_config.json",
                         "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
                (root / name).write_bytes(b"fixture")
            original = adapter_fingerprint(root)
            (root / "adapter_model.safetensors").write_bytes(b"changed")
            self.assertNotEqual(adapter_fingerprint(root), original)


if __name__ == "__main__":
    unittest.main()
