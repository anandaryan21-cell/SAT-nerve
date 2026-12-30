"""Known ranking and confusion cases for benchmark reporting."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from sat_nerve.metrics import binary_metrics


class MetricsTests(unittest.TestCase):
    def test_confusion_and_ranking(self):
        result = binary_metrics([0, 1, 0, 1], [0.1, 0.4, 0.35, 0.8])
        self.assertEqual((result["tp"], result["fp"], result["tn"], result["fn"]), (1, 0, 2, 1))
        self.assertAlmostEqual(result["f1"], 2 / 3)
        self.assertAlmostEqual(result["auc_roc"], 1.0)
        self.assertAlmostEqual(result["average_precision"], 1.0)
        imperfect_ranking = binary_metrics([0, 1, 0, 1], [0.1, 0.4, 0.5, 0.8])
        self.assertAlmostEqual(imperfect_ranking["auc_roc"], 3 / 4)
        self.assertAlmostEqual(imperfect_ranking["average_precision"], 5 / 6)

    def test_tied_scores_and_absent_class(self):
        tied = binary_metrics([0, 1], [0.5, 0.5])
        self.assertAlmostEqual(tied["auc_roc"], 0.5)
        self.assertAlmostEqual(tied["average_precision"], 0.5)
        absent = binary_metrics([0, 0], [0.1, 0.2])
        self.assertIsNone(absent["auc_roc"])
        self.assertIsNone(absent["average_precision"])


if __name__ == "__main__":
    unittest.main()
