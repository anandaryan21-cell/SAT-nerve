"""Fixed, channel-and-label-stratified validation split for OPSSAT-AD.

The split is selected only from the official training partition. It never
adds official test segments to either fit or validation groups.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict


def segment_key(segment) -> tuple[str, str]:
    return segment.channel, segment.segment_id


def make_validation_split(segments, *, seed: int = 2027, fraction: float = 0.20):
    if not 0 < fraction < 0.5:
        raise ValueError("fraction must be between zero and one half")
    groups = defaultdict(list)
    seen = set()
    for segment in segments:
        key = segment_key(segment)
        if key in seen:
            raise ValueError(f"Duplicate segment key: {key}")
        seen.add(key)
        if segment.is_train:
            groups[(segment.channel, segment.anomaly)].append(segment)
    if not groups:
        raise ValueError("No official training segments")

    validation_keys = set()
    strata = []
    for (channel, label), members in sorted(groups.items()):
        ranked = sorted(
            members,
            key=lambda s: (
                hashlib.sha256(
                    f"{seed}|{s.channel}|{s.segment_id}".encode("utf-8")
                ).digest(),
                s.segment_id,
            ),
        )
        n = len(ranked)
        n_validation = min(n - 1, max(1, int(n * fraction + 0.5))) if n >= 2 else 0
        validation_keys.update(segment_key(s) for s in ranked[:n_validation])
        strata.append({
            "channel": channel,
            "anomaly": label,
            "fit": n - n_validation,
            "validation": n_validation,
        })

    fit = [s for s in segments if s.is_train and segment_key(s) not in validation_keys]
    validation = [s for s in segments if s.is_train and segment_key(s) in validation_keys]
    if len(fit) + len(validation) != sum(s.is_train for s in segments):
        raise AssertionError("Training partition lost segments")
    if not fit or not validation:
        raise AssertionError("Fit/validation split is empty")
    if set(map(segment_key, fit)) & set(map(segment_key, validation)):
        raise AssertionError("Fit/validation overlap")
    return fit, validation, strata
