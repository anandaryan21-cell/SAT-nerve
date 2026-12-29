"""Print the official split and confirm the source dataset is unchanged."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sat_nerve.dataset import load_segments, split_summary  # noqa: E402

EXPECTED = {"train": {"normal": 1273, "anomaly": 321}, "test": {"normal": 416, "anomaly": 113}}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "raw" / "segments.csv")
    args = parser.parse_args()
    segments = load_segments(args.csv)
    summary = split_summary(segments)
    print(f"Segments: {len(segments)}; channels: {len(set(s.channel for s in segments))}")
    print(summary)
    if len(segments) != 2123 or summary != EXPECTED:
        raise SystemExit("Dataset does not match the published OPSSAT-AD split")


if __name__ == "__main__":
    main()
