"""Inspect recurring validation errors using original data and saved predictions.

Usage: python scripts/investigate_validation_errors.py --csv segments.csv
       --archive validation.zip --output results/error_investigation
Requires NumPy, Pillow and PyTorch.
"""
import argparse
import csv
import hashlib
import io
import json
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def describe(values):
    values = np.asarray(values)
    return {
        "length": len(values), "mean": float(values.mean()),
        "std": float(values.std()), "min": float(values.min()),
        "max": float(values.max()),
        "zero_fraction": float(np.mean(values == 0)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    # Also allow running the script from the staging workspace.
    if not (root / 'src').is_dir():
        root = args.csv.resolve().parents[1].parent / 'SAT-nerve'
    sys.path.insert(0, str(root / 'src'))
    from sat_nerve.dataset import load_segments
    from sat_nerve.validation import make_validation_split, segment_key
    from sat_nerve.preprocess import resample_and_standardize

    assert hashlib.md5(args.csv.read_bytes()).hexdigest() == '72f109630abb933a386106897a631188'
    fit, val, _ = make_validation_split(load_segments(args.csv))
    z = zipfile.ZipFile(args.archive)
    split = json.loads(z.read('split_manifest.json'))
    assert [list(segment_key(s)) for s in val] == split['validation_keys']
    assert [list(segment_key(s)) for s in fit] == split['fit_keys']
    probabilities = []
    for seed in (42, 1, 7, 123, 2024):
        rows = list(csv.DictReader(io.StringIO(z.read(f'run/seed_{seed}_validation_predictions.csv').decode())))
        assert [(r['channel'], r['segment_id']) for r in rows] == [segment_key(s) for s in val]
        probabilities.append([float(r['probability']) for r in rows])
    probabilities = np.array(probabilities)
    labels = np.array([s.anomaly for s in val])
    mistakes = (probabilities >= .5) != labels
    recurring = np.flatnonzero(mistakes.all(axis=0))
    fit_x = np.stack([resample_and_standardize(s.values).ravel() for s in fit])
    timestamps = defaultdict(list)
    for row in csv.DictReader(args.csv.open(encoding='utf-8-sig', newline='')):
        if row['train'] == '1':
            timestamps[row['channel'], row['segment']].append(np.datetime64(row['timestamp'].replace('Z', '')))
    def draw_trace(draw, rect, values, color, label):
        left, top, width, height = rect
        a = np.asarray(values)
        low, high = float(a.min()), float(a.max())
        span = high - low or 1
        points = [(left + j * width / max(1, len(a)-1), top + height - (v-low)*height/span) for j,v in enumerate(a)]
        draw.rectangle((left, top, left+width, top+height), outline='#b8c5d0')
        draw.line(points, fill=color, width=2)
        draw.text((left, top-24), label + f' | min {low:.4g}, max {high:.4g}', fill='#16263b', font=small)
    font_path = Path('C:/Windows/Fonts/arial.ttf')
    font = ImageFont.truetype(str(font_path), 23) if font_path.exists() else ImageFont.load_default(size=23)
    small = ImageFont.truetype(str(font_path), 16) if font_path.exists() else ImageFont.load_default(size=16)
    results = []
    args.output.mkdir(parents=True, exist_ok=True)
    for index in recurring:
        s = val[index]
        raw = np.array(s.values)
        normalized = resample_and_standardize(raw).ravel()
        same_channel = [i for i,a in enumerate(fit) if a.channel == s.channel]
        distances = np.sqrt(np.mean((fit_x-normalized)**2, axis=1))
        neighbors = []
        selected = []
        for label in (0, 1):
            candidates = [i for i in same_channel if fit[i].anomaly == label]
            selected.extend(sorted(candidates, key=lambda i: distances[i])[:1])
        for i in sorted(same_channel, key=lambda i: distances[i])[:5]:
            neighbors.append({'key': segment_key(fit[i]), 'anomaly': fit[i].anomaly,
                              'normalized_rmse': float(distances[i]), **describe(fit[i].values)})
        ts = timestamps[segment_key(s)]
        gaps = np.diff(np.array(ts)).astype('timedelta64[ms]').astype(float)/1000
        statistics = describe(raw)
        percentiles = {}
        for key,value in statistics.items():
            reference = [describe(fit[i].values)[key] for i in same_channel if fit[i].anomaly == 0]
            percentiles[key] = float(np.mean(np.array(reference) <= value) * 100)
        results.append({'channel': s.channel, 'segment_id': s.segment_id, 'anomaly': s.anomaly,
            'probabilities': probabilities[:,index].tolist(), 'raw': statistics,
            'normal_fit_percentiles': percentiles,
            'duration_seconds': float((ts[-1]-ts[0])/np.timedelta64(1,'s')),
            'min_gap_seconds': float(gaps.min()), 'max_gap_seconds': float(gaps.max()),
            'nonpositive_gaps': int(np.sum(gaps <= 0)),
            'normal_fit_count': sum(fit[i].anomaly == 0 for i in same_channel),
            'anomaly_fit_count': sum(fit[i].anomaly == 1 for i in same_channel),
            'nearest_normal_fit': {'key': segment_key(fit[selected[0]]), 'normalized_rmse': float(distances[selected[0]])},
            'nearest_anomaly_fit': {'key': segment_key(fit[selected[1]]), 'normalized_rmse': float(distances[selected[1]])},
            'nearest_five_same_channel_fit': neighbors})
        img = Image.new('RGB',(1400,860),'white')
        draw = ImageDraw.Draw(img)
        draw.text((40,20), f'{s.channel} / segment {s.segment_id} | label {s.anomaly} | wrong in all 5 seeds', fill='#16263b',font=font)
        draw.text((40,58), 'Anomaly scores: '+', '.join(f'{v:.4f}' for v in probabilities[:,index]),fill='#16263b',font=small)
        draw_trace(draw,(50,125,600,180),raw,'#225b94','Original segment (sample index)')
        draw_trace(draw,(740,125,600,180),normalized,'#225b94','Model input (normalized, 256 positions)')
        for row,i in enumerate(selected):
            a=fit[i]
            top=390+row*230
            draw_trace(draw,(50,top,600,160),a.values,'#087e79',f'Closest fit label {a.anomaly}, segment {a.segment_id}')
            draw_trace(draw,(740,top,600,160),fit_x[i],'#087e79',f'Normalized nearest label {a.anomaly}, RMSE {distances[i]:.3f}')
        img.save(args.output/f'{s.channel}_{s.segment_id}.png')
    # Determine whether any shared threshold could fix all four recurring errors.
    false_alarm_scores = probabilities[:, recurring[labels[recurring] == 0]]
    missed_scores = probabilities[:, recurring[labels[recurring] == 1]]
    report = {'seeds':[42,1,7,123,2024], 'recurring_errors':results,
        'shared_threshold_requirement':{
            'above_to_clear_all_recurring_false_alarms':float(false_alarm_scores.max()),
            'at_or_below_to_detect_all_recurring_misses':float(missed_scores.min())},
        'scope':'Descriptive investigation of training-derived validation errors. Neighbor distance is sample-aligned normalized RMSE. These observations generate hypotheses and do not establish physical causes or improvement.'}
    import torch
    from sat_nerve.model import OpsSatNet
    torch.set_num_threads(4)
    by_key = {segment_key(s):s for s in fit}
    neighbor_keys = sorted({tuple(row[field]['key']) for row in results for field in ('nearest_normal_fit','nearest_anomaly_fit')})
    inputs = torch.tensor(np.stack([resample_and_standardize(by_key[key].values) for key in neighbor_keys]))
    types = torch.tensor([by_key[key].sensor_type for key in neighbor_keys])
    neighbor_predictions = []
    for seed in report['seeds']:
        checkpoint = torch.load(io.BytesIO(z.read(f'run/seed_{seed}_fit_final.pt')),map_location='cpu',weights_only=True)
        model = OpsSatNet()
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        with torch.inference_mode():
            neighbor_predictions.append(model.predict_proba(inputs,types).tolist())
    report['neighbor_checkpoint_scores'] = [
        {'key':key,'label':by_key[key].anomaly,'scores':[row[i] for row in neighbor_predictions]}
        for i,key in enumerate(neighbor_keys)]
    (args.output/'investigation.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
