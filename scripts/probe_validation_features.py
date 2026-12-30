"""Probe local waveform sensitivity in four recurring validation errors.

Each intervention replaces a specified raw interval by a straight line
between its endpoints, then applies the original preprocessing. Other
intervals of the same width provide controls. Outputs describe model
behavior on artificial inputs and cannot measure detector improvement.
"""

import argparse
import csv
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont


CASES = {
    ('CADC0873', '453'): (0.40, 0.70, 'central plateau'),
    ('CADC0892', '936'): (0.14, 0.42, 'early shoulder'),
    ('CADC0894', '1098'): (0.72, 0.86, 'falling edge and following bump'),
    ('CADC0894', '1781'): (0.27, 0.36, 'small rising-edge feature'),
}
SEEDS = (42, 1, 7, 123, 2024)


def intervene(raw, start, end, strength):
    output = raw.copy()
    left = int(round(start * (len(raw) - 1)))
    right = int(round(end * (len(raw) - 1)))
    line = np.linspace(raw[left], raw[right], right-left+1)
    output[left:right+1] = (1-strength)*raw[left:right+1] + strength*line
    return output, left, right


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    if not (root / 'src').is_dir():
        root = args.csv.resolve().parents[1].parent / 'SAT-nerve'
    sys.path.insert(0, str(root / 'src'))
    from sat_nerve.dataset import load_segments
    from sat_nerve.validation import make_validation_split, segment_key
    from sat_nerve.preprocess import resample_and_standardize
    from sat_nerve.model import OpsSatNet

    if hashlib.md5(args.csv.read_bytes()).hexdigest() != '72f109630abb933a386106897a631188':
        raise ValueError('Unexpected dataset checksum')
    _, validation, _ = make_validation_split(load_segments(args.csv))
    archive = zipfile.ZipFile(args.archive)
    manifest = json.loads(archive.read('split_manifest.json'))
    if manifest['validation_keys'] != [list(segment_key(s)) for s in validation]:
        raise ValueError('Validation manifest mismatch')
    chosen = {segment_key(s):s for s in validation if segment_key(s) in CASES}
    if set(chosen) != set(CASES):
        raise ValueError('Expected cases absent from validation')
    inputs, types, records, raw_pairs = [], [], [], {}
    for key, (start, end, feature) in CASES.items():
        segment = chosen[key]
        raw = np.array(segment.values)
        intervals = [('target', start, end)]
        if key == ('CADC0894', '1098'):
            intervals.extend([('target_drop_only',0.72,0.79),('target_bump_only',0.79,0.86)])
        width = end-start
        for i, left in enumerate(np.linspace(0,1-width,9)):
            # Controls do not overlap the target interval.
            if left+width <= start or left >= end:
                intervals.append((f'control_{i}', float(left), float(left+width)))
        variants = [('original', 0., 0., 0.)]
        variants += [(name,left,right,strength) for name,left,right in intervals for strength in (0.5,1.)]
        for name,left,right,strength in variants:
            changed, first,last = intervene(raw,left,right,strength)
            original_x = resample_and_standardize(raw)
            changed_x = resample_and_standardize(changed)
            inputs.append(changed_x)
            types.append(segment.sensor_type)
            records.append({'channel':key[0],'segment_id':key[1], 'label':segment.anomaly,
                'intervention':name,'feature':feature,'strength':strength,
                'start_fraction':left,'end_fraction':right,'first_sample':first,'last_sample':last,
                'input_rmse':float(np.sqrt(np.mean((changed_x-original_x)**2)))})
            if name == 'target' and strength == 1:
                raw_pairs[key] = (raw,changed,first,last)
    torch.set_num_threads(4)
    x = torch.tensor(np.stack(inputs))
    types = torch.tensor(types)
    all_logits = []
    for seed in SEEDS:
        checkpoint = torch.load(io.BytesIO(archive.read(f'run/seed_{seed}_fit_final.pt')),map_location='cpu',weights_only=True)
        model = OpsSatNet()
        model.load_state_dict(checkpoint['model_state_dict'])
        model.eval()
        with torch.inference_mode():
            logits = torch.cat([model(x[i:i+32],types[i:i+32]) for i in range(0,len(x),32)])
        all_logits.append(logits.numpy())
    all_logits = np.array(all_logits)
    probabilities = 1/(1+np.exp(-all_logits))
    baseline = {}
    for i,row in enumerate(records):
        key = row['channel'],row['segment_id']
        if row['intervention'] == 'original':
            baseline[key] = i
        original_index = baseline[key]
        row['scores'] = probabilities[:,i].tolist()
        row['logit_changes'] = (all_logits[:,i]-all_logits[:,original_index]).tolist()
        row['mean_score'] = float(probabilities[:,i].mean())
        row['mean_logit_change'] = float(np.mean(row['logit_changes']))
        row['decisions_anomaly'] = int(np.sum(probabilities[:,i] >= .5))
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'feature_probes.json').write_text(json.dumps({'seeds':SEEDS,'records':records},indent=2)+'\n',encoding='utf8')
    with (args.output/'feature_probes.csv').open('w',newline='',encoding='utf8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = []
    font_path = Path('C:/Windows/Fonts/arial.ttf')
    font = ImageFont.truetype(str(font_path),19) if font_path.exists() else ImageFont.load_default(size=19)
    for key,(raw,changed,first,last) in raw_pairs.items():
        rows = [r for r in records if (r['channel'],r['segment_id']) == key]
        image=Image.new('RGB',(1100,760),'white')
        draw=ImageDraw.Draw(image)
        draw.text((35,15),f'{key[0]} / {key[1]} - {CASES[key][2]}',fill='#14273b',font=font)
        low,high=float(min(raw.min(),changed.min())),float(max(raw.max(),changed.max()))
        def points(values):
            return [(40+i*1000/(len(values)-1),300-(v-low)*220/(high-low or 1)) for i,v in enumerate(values)]
        draw.rectangle((40+first*1000/(len(raw)-1),75,40+last*1000/(len(raw)-1),305),fill='#fff0d8')
        draw.line(points(raw),fill='#235c99',width=3)
        draw.line(points(changed),fill='#cf5a22',width=2)
        draw.text((40,325),'Blue original / orange modified. Shading marks the replaced raw interval.',fill='#14273b',font=font)
        original=rows[0]
        selected=[r for r in rows if r['intervention'].startswith('target')]
        for j,row in enumerate([original]+selected):
            draw.text((40,365+j*40),f"{row['intervention']} strength {row['strength']:.1f} | mean score {row['mean_score']:.6f} | anomaly decisions {row['decisions_anomaly']}/5",fill='#14273b',font=font)
        draw.text((40,710),'Artificial-input sensitivity probe. Score changes do not establish detection accuracy.',fill='#764623',font=font)
        image.save(args.output/f'{key[0]}_{key[1]}_probe.png')
        controls=[r for r in rows if r['intervention'].startswith('control') and r['strength']==1]
        summary.append({'key':key,'original_mean':original['mean_score'],
            'target':[{'name':r['intervention'],'strength':r['strength'],'mean':r['mean_score'],'decisions':r['decisions_anomaly'],'logit_changes':r['logit_changes']} for r in selected],
            'controls':[{'start':r['start_fraction'],'mean':r['mean_score'],'decisions':r['decisions_anomaly'],'rmse':r['input_rmse']} for r in controls]})
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == '__main__':
    main()
