"""Write a reproducible OPSSAT-AD model-validation manifest.

Example: python scripts/make_model_validation_split.py --csv path/to/segments.csv
The JSON goes under ignored results/; no official test IDs are exported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sat_nerve.dataset import load_segments  # noqa: E402
from sat_nerve.validation import make_validation_split, segment_key  # noqa: E402

EXPECTED_MD5 = "72f109630abb933a386106897a631188"


def md5_file(path):
    digest = hashlib.md5()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "raw" / "segments.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "model_validation_split_2027.json")
    args = parser.parse_args()
    source_md5 = md5_file(args.csv)
    if source_md5 != EXPECTED_MD5:
        raise SystemExit(f"Unexpected dataset MD5: {source_md5}")
    segments = load_segments(args.csv)
    counts = Counter((s.is_train, s.anomaly) for s in segments)
    expected = {(True, 0): 1273, (True, 1): 321, (False, 0): 416, (False, 1): 113}
    if counts != expected or len(segments) != 2123:
        raise SystemExit(f"Unexpected official dataset split: {counts}")

    fit, validation, strata = make_validation_split(segments)
    manifest = {
        "protocol": "train_only_stratified_channel_label_v1",
        "dataset_md5": source_md5,
        "selection_seed": 2027,
        "target_fraction": 0.20,
        "fit_count": len(fit),
        "validation_count": len(validation),
        "fit_anomaly_count": sum(s.anomaly for s in fit),
        "validation_anomaly_count": sum(s.anomaly for s in validation),
        "strata": strata,
        "fit_keys": [list(segment_key(s)) for s in fit],
        "validation_keys": [list(segment_key(s)) for s in validation],
        "notes": [
            "Only official training segments are partitioned; official test segments are absent.",
            "Sparse channel/label strata have limited validation reliability.",
            "This random-stratified split does not prove temporal or cross-mission independence.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Fit: {len(fit)} ({sum(s.anomaly for s in fit)} anomalies)")
    print(f"Validation: {len(validation)} ({sum(s.anomaly for s in validation)} anomalies)")
    print(f"Manifest: {args.output}")


if __name__ == "__main__":
    main()
