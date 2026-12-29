"""Paper-described sample-index resampling and instance normalization."""

from __future__ import annotations

import numpy as np


def resample_and_standardize(values, length: int = 256, epsilon: float = 1e-8) -> np.ndarray:
    """Return one float32 segment of shape ``(1, length)``.

    The paper specifies linear interpolation over normalized *sample index*,
    then (x - mean) / (std + epsilon). Its published text does not state the
    numeric epsilon; 1e-8 is an explicit provisional assumption to verify.
    """
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("A segment needs at least two finite samples")
    if length < 2 or epsilon <= 0:
        raise ValueError("length must be >=2 and epsilon must be positive")
    old_positions = np.linspace(0.0, 1.0, num=len(x), dtype=np.float64)
    new_positions = np.linspace(0.0, 1.0, num=length, dtype=np.float64)
    resampled = np.interp(new_positions, old_positions, x)
    normalized = (resampled - resampled.mean()) / (resampled.std() + epsilon)
    return normalized.astype(np.float32)[None, :]
