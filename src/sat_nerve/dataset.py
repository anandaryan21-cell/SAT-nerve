"""Load the official OPSSAT-AD raw segments without changing the split."""

from __future__ import annotations

import csv
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


MAGNETOMETER_CHANNELS = frozenset({"CADC0872", "CADC0873", "CADC0874"})
PHOTODIODE_CHANNELS = frozenset({
    "CADC0884", "CADC0886", "CADC0888", "CADC0890", "CADC0892", "CADC0894"
})
ALL_CHANNELS = MAGNETOMETER_CHANNELS | PHOTODIODE_CHANNELS


@dataclass(frozen=True)
class Segment:
    channel: str
    segment_id: str
    anomaly: int
    is_train: bool
    sensor_type: int  # 0 = magnetometer, 1 = photodiode
    values: tuple[float, ...]


def load_segments(csv_path: str | Path) -> list[Segment]:
    """Group sample rows by channel/segment; preserve official metadata.

    The source CSV has a textual ``label`` column that is not the binary
    target. ``anomaly`` is the 0/1 target. The official split is ``train``.
    """
    grouped: dict[tuple[str, str], dict] = {}
    path = Path(csv_path)
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"channel", "segment", "value", "anomaly", "train"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing columns: {sorted(required - set(reader.fieldnames or []))}")
        for row_number, row in enumerate(reader, start=2):
            channel = row["channel"].strip()
            if channel not in ALL_CHANNELS:
                raise ValueError(f"Unknown channel on row {row_number}: {channel!r}")
            anomaly, train = row["anomaly"].strip(), row["train"].strip()
            if anomaly not in {"0", "1"} or train not in {"0", "1"}:
                raise ValueError(f"Nonbinary anomaly/train on row {row_number}")
            value = float(row["value"])
            if not math.isfinite(value):
                raise ValueError(f"Nonfinite telemetry value on row {row_number}")
            key = channel, row["segment"].strip()
            if not key[1]:
                raise ValueError(f"Empty segment ID on row {row_number}")
            entry = grouped.setdefault(key, {"anomaly": anomaly, "train": train, "values": []})
            if (entry["anomaly"], entry["train"]) != (anomaly, train):
                raise ValueError(f"Inconsistent label or split in segment {key}")
            entry["values"].append(value)
    return [
        Segment(
            channel=channel,
            segment_id=segment_id,
            anomaly=int(entry["anomaly"]),
            is_train=entry["train"] == "1",
            sensor_type=0 if channel in MAGNETOMETER_CHANNELS else 1,
            values=tuple(entry["values"]),
        )
        for (channel, segment_id), entry in grouped.items()
    ]


def split_summary(segments: list[Segment]) -> dict[str, dict[str, int]]:
    counts = Counter(("train" if s.is_train else "test", "anomaly" if s.anomaly else "normal") for s in segments)
    return {
        split: {label: counts[(split, label)] for label in ("normal", "anomaly")}
        for split in ("train", "test")
    }
