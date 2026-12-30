"""Binary segment-level metrics without a scikit-learn runtime dependency."""

from __future__ import annotations

import math

import numpy as np


def binary_metrics(labels, probabilities, threshold: float = 0.5) -> dict:
    """Compute test metrics with anomaly as the positive class.

    Average precision uses each distinct score as a threshold. AUC is the
    fraction of positive-negative pairs correctly ranked, with ties worth 0.5.
    Undefined ranking metrics return ``None`` when a class is absent.
    """
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    if y.ndim != 1 or p.ndim != 1 or y.shape != p.shape or not len(y):
        raise ValueError("labels and probabilities must be nonempty equal-length vectors")
    if not np.isin(y, (0, 1)).all() or not np.isfinite(p).all():
        raise ValueError("labels must be binary and probabilities finite")
    if (p < 0).any() or (p > 1).any() or not (0 < threshold < 1):
        raise ValueError("probabilities and threshold must be in [0, 1]")

    predicted = p >= threshold
    positive = y == 1
    tp = int(np.count_nonzero(predicted & positive))
    fp = int(np.count_nonzero(predicted & ~positive))
    tn = int(np.count_nonzero(~predicted & ~positive))
    fn = int(np.count_nonzero(~predicted & positive))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denominator if denominator else 0.0

    auc_roc = None
    average_precision = None
    pos_count = int(positive.sum())
    neg_count = len(y) - pos_count
    if pos_count and neg_count:
        pos_scores = p[positive, None]
        neg_scores = p[~positive][None, :]
        auc_roc = float(((pos_scores > neg_scores) + 0.5 * (pos_scores == neg_scores)).mean())
    if pos_count:
        order = np.argsort(-p, kind="mergesort")
        sorted_p = p[order]
        cumulative_tp = np.cumsum(y[order])
        group_ends = np.flatnonzero(np.r_[sorted_p[1:] != sorted_p[:-1], True])
        tp_at_threshold = cumulative_tp[group_ends]
        precision_at_threshold = tp_at_threshold / (group_ends + 1)
        recall_increment = np.diff(np.r_[0, tp_at_threshold]) / pos_count
        average_precision = float(np.sum(precision_at_threshold * recall_increment))

    return {
        "count": len(y), "positives": pos_count, "negatives": neg_count,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "accuracy": (tp + tn) / len(y),
        "precision": precision, "recall": recall, "f1": f1, "mcc": mcc,
        "auc_roc": auc_roc, "average_precision": average_precision,
        "threshold": threshold,
    }
