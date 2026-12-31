"""Fit-only evidence scaling and training-only raw timestamp preparation."""
import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from .dataset import load_segments
from .evidence import FEATURE_NAMES, extract_evidence
from .preprocess import resample_and_standardize

EXPECTED_MD5 = '72f109630abb933a386106897a631188'
FEATURE_CONVENTIONS = (
    'ln(1+n_samples), dimensionless; natural logarithm',
    'ln(1+elapsed_duration_seconds), implicit reference 1 second',
    'Arithmetic mean in original native signal units; no channel conversion',
    'ln(max(population_std_native_units,1e-12)), numerical native-unit convention',
    'ln(max(peak_to_peak_native_units,1e-12)), numerical native-unit convention',
    'ln(1+mean_gap_seconds), implicit reference 1 second',
    'Population std of timestamp gaps / mean gap, dimensionless',
    'Largest absolute adjacent value change / full segment range',
    'Sum of absolute adjacent value changes / full segment range',
    'Population third standardized moment; zero for constant signals',
    'Population fourth standardized moment minus 3; -3 for constants',
    'First global argmax index / (n_samples-1), normalized sample index',
    'Largest preceding peak-to-trough fall up to first global maximum / full range',
    'Largest trough-to-later-value rise after first global maximum / full range',
    'Fraction of adjacent raw differences exactly zero',
)


def membership_hash(keys):
    return hashlib.sha256(json.dumps([list(k) for k in keys], separators=(',', ':')).encode()).hexdigest()


@dataclass(frozen=True)
class EvidenceScaler:
    mean: tuple
    scale: tuple
    fitting_std: tuple
    fit_count: int
    fit_membership_sha256: str

    @classmethod
    def fit(cls, fitting_features, fitting_keys):
        x = np.asarray(fitting_features, dtype=np.float64)
        if x.ndim != 2 or x.shape != (len(fitting_keys), len(FEATURE_NAMES)) or not len(x) or not np.isfinite(x).all():
            raise ValueError('Expected finite fitting-only feature matrix and matching keys')
        if len(set(map(tuple, fitting_keys))) != len(fitting_keys):
            raise ValueError('Duplicate fitting membership')
        mean = x.mean(axis=0)
        std = x.std(axis=0, ddof=0)
        scale = np.where(std < 1e-12, 1.0, std)
        return cls(tuple(mean.tolist()), tuple(scale.tolist()), tuple(std.tolist()),
                   len(x), membership_hash(fitting_keys))

    def transform(self, features):
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != len(FEATURE_NAMES) or not np.isfinite(x).all():
            raise ValueError('Expected finite matrix of 15 features in documented order')
        result = ((x - self.mean) / self.scale).astype(np.float32)
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite scaled evidence')
        return result

    def to_dict(self):
        return dict(schema='fit_only_evidence_scaler_v1', feature_names=list(FEATURE_NAMES),
                    feature_conventions=list(FEATURE_CONVENTIONS), mean=list(self.mean),
                    scale=list(self.scale), fitting_std=list(self.fitting_std), ddof=0,
                    standard_deviation_floor=1e-12, low_std_scale=1.0,
                    fit_count=self.fit_count, fit_membership_sha256=self.fit_membership_sha256,
                    timestamp_convention='Timezone-aware ISO timestamps, subtract first timestamp, elapsed seconds')

    @classmethod
    def from_dict(cls, value):
        if value['schema'] != 'fit_only_evidence_scaler_v1' or value['feature_names'] != list(FEATURE_NAMES):
            raise ValueError('Feature schema/order mismatch')
        if value['feature_conventions'] != list(FEATURE_CONVENTIONS) or value['ddof'] != 0:
            raise ValueError('Feature conventions mismatch')
        if value['standard_deviation_floor'] != 1e-12 or value['low_std_scale'] != 1.0:
            raise ValueError('Scaler rule mismatch')
        arrays = [np.asarray(value[k], dtype=np.float64) for k in ('mean', 'scale', 'fitting_std')]
        if any(a.shape != (15,) or not np.isfinite(a).all() for a in arrays):
            raise ValueError('Invalid scaler statistics')
        if (arrays[1] <= 0).any() or (arrays[2] < 0).any():
            raise ValueError('Invalid scaler scale or standard deviation')
        if not np.array_equal(arrays[1], np.where(arrays[2] < 1e-12, 1.0, arrays[2])):
            raise ValueError('Scale does not follow fitting-standard-deviation rule')
        if value['fit_count'] < 1:
            raise ValueError('Empty scaler fit')
        return cls(tuple(arrays[0].tolist()), tuple(arrays[1].tolist()), tuple(arrays[2].tolist()),
                   value['fit_count'], value['fit_membership_sha256'])


def elapsed_seconds(timestamp_strings):
    timestamps = [datetime.fromisoformat(t.replace('Z', '+00:00')) for t in timestamp_strings]
    if len(timestamps) < 2 or any(t.tzinfo is None for t in timestamps):
        raise ValueError('Expected >=2 timezone-aware ISO timestamps')
    seconds = np.asarray([(t - timestamps[0]).total_seconds() for t in timestamps], dtype=np.float64)
    if not np.isfinite(seconds).all() or (np.diff(seconds) <= 0).any():
        raise ValueError('Timestamps must be finite and strictly increasing')
    return seconds


def raw_training_records(csv_path, selected_keys):
    selected = set(map(tuple, selected_keys))
    records = {}
    with csv_path.open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            # Exclude train=0 before reading its values or timestamps in this branch.
            if row['train'].strip() != '1':
                continue
            key = row['channel'].strip(), row['segment'].strip()
            if key not in selected:
                continue
            entry = records.setdefault(key, dict(values=[], timestamps=[]))
            entry['values'].append(float(row['value']))
            entry['timestamps'].append(row['timestamp'])
    if set(records) != selected:
        raise ValueError('Missing training-only raw records')
    return records


def load_development_split(csv_path, split_path):
    if hashlib.md5(csv_path.read_bytes()).hexdigest() != EXPECTED_MD5:
        raise ValueError('Dataset MD5 mismatch')
    split = json.loads(split_path.read_text(encoding='utf-8'))
    if split['dataset_md5'] != EXPECTED_MD5 or split['selection_seed'] != 2027 or split['protocol'] != 'train_only_stratified_channel_label_v1':
        raise ValueError('Unexpected fixed development split')
    all_segments = load_segments(csv_path)  # Full CSV integrity check only.
    if Counter((s.is_train, s.anomaly) for s in all_segments) != {(True, 0): 1273, (True, 1): 321, (False, 0): 416, (False, 1): 113}:
        raise ValueError('Official CSV integrity counts changed')
    training = {(s.channel, s.segment_id): s for s in all_segments if s.is_train}
    fit = [tuple(k) for k in split['fit_keys']]
    val = [tuple(k) for k in split['validation_keys']]
    if len(fit) != len(set(fit)) or len(val) != len(set(val)) or set(fit) & set(val) or set(fit) | set(val) != set(training):
        raise ValueError('Fit/validation must partition train=1 without overlap')
    if Counter(training[k].anomaly for k in fit) != {0: 1019, 1: 256} or Counter(training[k].anomaly for k in val) != {0: 254, 1: 65}:
        raise ValueError('Wrong fit/validation counts')
    return split, [training[k] for k in fit], [training[k] for k in val]


def prepare_partitions(csv_path, split_path, *, include_validation=True):
    split, fit, validation = load_development_split(csv_path, split_path)
    selected = fit + validation if include_validation else fit
    raw = raw_training_records(csv_path, [(s.channel, s.segment_id) for s in selected])

    def arrays(segments):
        evidence = []
        for s in segments:
            record = raw[s.channel, s.segment_id]
            if tuple(record['values']) != s.values:
                raise ValueError('Raw waveform order does not match signal path')
            evidence.append(extract_evidence(record['values'], elapsed_seconds(record['timestamps'])))
        return dict(signal=np.stack([resample_and_standardize(s.values) for s in segments]),
                    sensor_type=np.asarray([s.sensor_type for s in segments], dtype=np.int64),
                    label=np.asarray([s.anomaly for s in segments], dtype=np.float32),
                    raw_evidence=np.stack(evidence))

    fit_arrays = arrays(fit)
    scaler = EvidenceScaler.fit(fit_arrays['raw_evidence'], [(s.channel, s.segment_id) for s in fit])
    fit_arrays['evidence'] = scaler.transform(fit_arrays['raw_evidence'])
    val_arrays = arrays(validation) if include_validation else None
    if val_arrays is not None:
        val_arrays['evidence'] = scaler.transform(val_arrays['raw_evidence'])
    return split, fit, validation, fit_arrays, val_arrays, scaler
