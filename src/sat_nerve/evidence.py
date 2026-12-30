"""Generic segment evidence for an auxiliary anomaly detector.

No channel identities, segment identities, labels or fixed event locations
are inputs. Timestamps must be in seconds and strictly increasing.
"""
import numpy as np

FEATURE_NAMES = (
    'log_samples', 'log_duration', 'mean', 'log_std', 'log_range',
    'log_mean_gap', 'gap_cv', 'largest_step_ratio', 'variation_ratio',
    'skewness', 'excess_kurtosis', 'peak_position',
    'prepeak_downturn_ratio', 'postpeak_rebound_ratio', 'flat_step_fraction',
)


def largest_rise(values):
    return float(np.max(values-np.minimum.accumulate(values)))


def extract_evidence(values, timestamps):
    x = np.asarray(values, dtype=np.float64)
    t = np.asarray(timestamps, dtype=np.float64)
    if x.ndim != 1 or t.shape != x.shape or len(x) < 2:
        raise ValueError('Expected matching one-dimensional sequences of length >= 2')
    if not np.isfinite(x).all() or not np.isfinite(t).all():
        raise ValueError('Inputs must be finite')
    gaps = np.diff(t)
    if np.any(gaps <= 0):
        raise ValueError('Timestamps must be strictly increasing')
    spread = float(np.ptp(x))
    std = float(x.std())
    delta = np.diff(x)
    peak = int(np.argmax(x))
    normalized = (x-x.mean())/std if std else np.zeros_like(x)
    ratios = (
        float(np.max(np.abs(delta)))/spread,
        float(np.sum(np.abs(delta)))/spread,
        largest_rise(-x[:peak+1])/spread,
        largest_rise(x[peak:])/spread,
    ) if spread else (0., 0., 0., 0.)
    # A shared numerical floor stabilizes logarithms of constant signals.
    features = np.array([
        np.log1p(len(x)), np.log1p(t[-1]-t[0]), float(x.mean()),
        np.log(max(std,1e-12)), np.log(max(spread,1e-12)),
        np.log1p(gaps.mean()), gaps.std()/gaps.mean(), ratios[0], ratios[1],
        float(np.mean(normalized**3)), float(np.mean(normalized**4))-3.,
        peak/(len(x)-1), ratios[2], ratios[3], float(np.mean(delta == 0)),
    ])
    if not np.isfinite(features).all():
        raise ValueError('Feature computation overflowed')
    return features
