"""Describe local shape features in fitting-only photodiode segments.

Binary labels describe whole segments. Feature associations do not establish
which local event an annotator judged abnormal.
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def rebound(values):
    """Largest subsequent rise from a running minimum, including its endpoints."""
    minimum = 0
    best = (0., 0, 0)
    for i in range(1, len(values)):
        rise = float(values[i] - values[minimum])
        if rise > best[0]:
            best = (rise, minimum, i)
        if values[i] < values[minimum]:
            minimum = i
    return best


def features(values, seconds):
    raw = np.array(values, dtype=float)
    amplitude = float(np.ptp(raw))
    peak = int(np.argmax(raw))
    height, low, high = rebound(raw[peak:])
    return {
        'amplitude': amplitude,
        'duration_seconds': float(seconds[-1]-seconds[0]),
        'samples': len(raw),
        'postpeak_rebound_ratio': height/amplitude if amplitude else 0.,
        'postpeak_rise_seconds': float(seconds[peak+high]-seconds[peak+low]),
        'postpeak_rise_fraction': (high-low)/max(1,len(raw)-1),
        'max_downstep_ratio': float(max(0., -np.diff(raw).min())/amplitude) if amplitude else 0.,
        'prepeak_downturn_ratio': rebound(-raw[:peak+1])[0]/amplitude if amplitude else 0.,
        'zero_fraction': float(np.mean(raw == 0)),
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    if not (root/'src').is_dir():
        root=args.csv.resolve().parents[1].parent/'SAT-nerve'
    sys.path.insert(0,str(root/'src'))
    from sat_nerve.dataset import load_segments
    from sat_nerve.validation import make_validation_split,segment_key
    from sat_nerve.metrics import binary_metrics

    if hashlib.md5(args.csv.read_bytes()).hexdigest()!='72f109630abb933a386106897a631188':
        raise ValueError('Dataset checksum mismatch')
    fit,_,_=make_validation_split(load_segments(args.csv))
    selected=[s for s in fit if s.sensor_type==1]
    keys={segment_key(s) for s in selected}
    timestamps=defaultdict(list)
    for row in csv.DictReader(args.csv.open(encoding='utf-8-sig',newline='')):
        key=row['channel'],row['segment']
        if key in keys:
            timestamps[key].append(np.datetime64(row['timestamp'].replace('Z','')))
    rows=[]
    for s in selected:
        ts=np.array(timestamps[segment_key(s)])
        seconds=(ts-ts[0])/np.timedelta64(1,'s')
        if np.any(np.diff(seconds)<=0):
            raise ValueError('Nonpositive timestamp spacing')
        rows.append({'channel':s.channel,'segment_id':s.segment_id,'label':s.anomaly,**features(s.values,seconds)})
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'fitting_bump_features.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summaries=[]
    for channel in sorted({r['channel'] for r in rows}):
        channel_rows=[r for r in rows if r['channel']==channel]
        groups={label:[r for r in channel_rows if r['label']==label] for label in (0,1)}
        info={'channel':channel,'normal_count':len(groups[0]),'anomaly_count':len(groups[1]),'features':{}}
        for feature in ('postpeak_rebound_ratio','postpeak_rise_seconds','postpeak_rise_fraction','max_downstep_ratio','prepeak_downturn_ratio','duration_seconds','amplitude'):
            entry={}
            for label in (0,1):
                values=[r[feature] for r in groups[label]]
                entry[str(label)]={
                    'quartiles':np.quantile(values,[.25,.5,.75]).tolist(),
                    'range':[min(values),max(values)],
                } if values else None
            info['features'][feature]=entry
            values=np.array([r[feature] for r in channel_rows])
            scaled=(values-values.min())/(np.ptp(values) or 1)
            entry['fitting_auc_higher_predicts_anomaly']=binary_metrics([r['label'] for r in channel_rows],scaled)['auc_roc']
        for label in (0,1):
            group=groups[label]
            info[f'label_{label}_rebound_above_2percent']=sum(r['postpeak_rebound_ratio']>=.02 for r in group)
        # Exploratory discrimination of the single feature on fitting data.
        info['rebound_fitting_auc']=binary_metrics(
            [r['label'] for r in channel_rows],
            [min(1.,max(0.,r['postpeak_rebound_ratio'])) for r in channel_rows])['auc_roc']
        summaries.append(info)
    (args.output/'summary.json').write_text(json.dumps(summaries,indent=2)+'\n',encoding='utf8')
    font_path=Path('C:/Windows/Fonts/arial.ttf')
    font=ImageFont.truetype(str(font_path),18) if font_path.exists() else ImageFont.load_default(size=18)
    image=Image.new('RGB',(1300,1050),'white')
    draw=ImageDraw.Draw(image)
    draw.text((35,15),'Fitting data only - photodiode post-peak rebounds',fill='#14273b',font=font)
    draw.text((35,45),'Blue normal segments / orange anomalous segments. Labels describe entire segments.',fill='#14273b',font=font)
    for index,summary in enumerate(summaries):
        channel=summary['channel']
        left=65+(index%2)*640
        top=120+(index//2)*295
        draw.text((left,top-30),f"{channel}: normal {summary['normal_count']}, anomaly {summary['anomaly_count']}",fill='#14273b',font=font)
        draw.rectangle((left,top,left+530,top+200),outline='#a0afbf')
        selected_rows=[r for r in rows if r['channel']==channel]
        max_duration=max(r['duration_seconds'] for r in selected_rows)
        for r in selected_rows:
            x=left+530*np.log1p(r['duration_seconds'])/np.log1p(max_duration)
            y=top+200-200*r['postpeak_rebound_ratio']
            color='#cf5a22' if r['label'] else '#235c99'
            if r['label']:
                draw.line((x-4,y-4,x+4,y+4),fill=color,width=2)
                draw.line((x-4,y+4,x+4,y-4),fill=color,width=2)
            else:
                draw.ellipse((x-3,y-3,x+3,y+3),outline=color,width=2)
        draw.text((left,top+208),f'Duration 0 to {max_duration:.0f}s (log1p scale)',fill='#14273b',font=font)
        draw.text((left,top+234),'Vertical: rebound / full range, 0 to 1',fill='#14273b',font=font)
    image.save(args.output/'fitting_bump_distributions.png')
    print(json.dumps(summaries,indent=2))


if __name__=='__main__':
    main()
