import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sat_nerve.dataset import load_segments, split_summary
from sat_nerve.preprocess import resample_and_standardize


class DatasetTests(unittest.TestCase):
    def test_binary_anomaly_column_and_official_split_are_used(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "segments.csv"
            with source.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["channel", "segment", "value", "label", "anomaly", "train"])
                writer.writeheader()
                writer.writerows([
                    {"channel": "CADC0872", "segment": "1", "value": "1", "label": "anomaly", "anomaly": "0", "train": "1"},
                    {"channel": "CADC0872", "segment": "1", "value": "2", "label": "anomaly", "anomaly": "0", "train": "1"},
                    {"channel": "CADC0884", "segment": "1", "value": "3", "label": "anomaly", "anomaly": "1", "train": "0"},
                    {"channel": "CADC0884", "segment": "1", "value": "4", "label": "anomaly", "anomaly": "1", "train": "0"},
                ])
            segments = load_segments(source)
        self.assertEqual(len(segments), 2)
        self.assertEqual([s.anomaly for s in segments], [0, 1])
        self.assertEqual([s.sensor_type for s in segments], [0, 1])
        self.assertEqual(split_summary(segments), {"train": {"normal": 1, "anomaly": 0}, "test": {"normal": 0, "anomaly": 1}})

    def test_sample_index_preprocessing(self):
        values = resample_and_standardize([1.0, 3.0], length=5)
        self.assertEqual(values.shape, (1, 5))
        self.assertAlmostEqual(float(values.mean()), 0.0, places=6)
        self.assertAlmostEqual(float(values.std()), 1.0, places=6)
        self.assertTrue((resample_and_standardize([2.0, 2.0]) == 0).all())


if __name__ == "__main__":
    unittest.main()
