import copy
import json
import unittest

from finetune_conditions import answer_for, score
from score_supplement import verify_protocol


class ScoreSupplementTests(unittest.TestCase):
    def fixture(self):
        labels = ["maize_healthy", "maize_common_rust"]
        answers = [dict(sha256=str(i), truth=label, prediction=label, raw=json.dumps(answer_for(label)))
                   for i, label in enumerate(labels)]
        return labels, {**score(labels, labels, labels), "answers": answers}

    def test_matched_outputs_are_recomputed(self):
        labels, result = self.fixture()
        verified = verify_protocol(result, copy.deepcopy(result), labels)
        self.assertEqual(verified["images"], 2)
        self.assertEqual(verified["after_accuracy"], 1)
        self.assertEqual(verified["regressed"], 0)

    def test_changed_gold_outputs_and_metrics_fail(self):
        labels, result = self.fixture()
        for mutate in (lambda r: r["answers"][0].update(sha256="different"),
                       lambda r: r["answers"][0].update(raw="healthy"),
                       lambda r: r.update(joint_accuracy=0)):
            changed = copy.deepcopy(result)
            mutate(changed)
            with self.assertRaises(ValueError):
                verify_protocol(result, changed, labels)


if __name__ == "__main__":
    unittest.main()
