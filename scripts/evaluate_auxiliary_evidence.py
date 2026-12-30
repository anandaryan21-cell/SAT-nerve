"""Fitting-only internal evaluation of a generic linear evidence detector.

This experiment evaluates an auxiliary candidate. Combining it with the CNN
requires CNN predictions from examples excluded from CNN fitting.
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


def fit_and_predict(x, y, train, evaluate):
    mean = x[train].mean(axis=0)
    scale = x[train].std(axis=0)
    scale[scale < 1e-12] = 1.
    a = torch.tensor((x[train]-mean)/scale, dtype=torch.float64)
    labels = torch.tensor(y[train], dtype=torch.float64)
    b = torch.tensor((x[evaluate]-mean)/scale, dtype=torch.float64)
    model = torch.nn.Linear(x.shape[1],1,dtype=torch.float64)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    optimizer = torch.optim.LBFGS(model.parameters(), max_iter=100, line_search_fn='strong_wolfe')
    positives = float(labels.sum())
    if not 0 < positives < len(labels):
        raise ValueError('Fitting fold needs both classes')
    weight = torch.tensor((len(labels)-positives)/positives, dtype=torch.float64)
    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(model(a).squeeze(1),labels,pos_weight=weight)
        loss = loss + 0.01*torch.sum(model.weight**2)/2
        loss.backward()
        return loss
    optimizer.step(closure)
    with torch.inference_mode():
        p = torch.sigmoid(model(b).squeeze(1)).numpy()
    if not np.isfinite(p).all():
        raise RuntimeError('Nonfinite auxiliary predictions')
    return p, {'mean':mean.tolist(),'scale':scale.tolist(),
        'weights':model.weight.detach().numpy().ravel().tolist(),
        'bias':float(model.bias.detach().item())}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    if not (root/'src').is_dir():
        root=args.csv.resolve().parents[1].parent/'SAT-nerve'
    sys.path.insert(0,str(root/'src'))
    from sat_nerve.dataset import load_segments
    from sat_nerve.validation import make_validation_split,segment_key
    from sat_nerve.evidence import extract_evidence,FEATURE_NAMES
    from sat_nerve.metrics import binary_metrics

    if hashlib.md5(args.csv.read_bytes()).hexdigest()!='72f109630abb933a386106897a631188':
        raise ValueError('Unexpected dataset checksum')
    fit,_,_=make_validation_split(load_segments(args.csv))
    keys={segment_key(s) for s in fit}
    times=defaultdict(list)
    for row in csv.DictReader(args.csv.open(encoding='utf-8-sig',newline='')):
        key=row['channel'],row['segment']
        if key in keys:
            times[key].append(np.datetime64(row['timestamp'].replace('Z','')))
    x=[]
    for segment in fit:
        t=np.array(times[segment_key(segment)])
        seconds=(t-t[0])/np.timedelta64(1,'s')
        x.append(extract_evidence(segment.values,seconds))
    x=np.stack(x)
    y=np.array([s.anomaly for s in fit])
    channels=np.array([s.channel for s in fit])
    strata=defaultdict(list)
    for i,s in enumerate(fit):
        strata[s.channel,s.anomaly].append(i)
    fold_ids=np.zeros(len(fit),dtype=int)
    for indices in strata.values():
        ranked=sorted(indices,key=lambda i:hashlib.sha256(f'2028|{fit[i].channel}|{fit[i].segment_id}'.encode()).digest())
        for position,index in enumerate(ranked):
            fold_ids[index]=position%5
    torch.set_num_threads(4)
    args.output.mkdir(parents=True,exist_ok=True)
    reports={}
    for protocol in ('stratified_five_fold','leave_channel_out'):
        predictions=np.full(len(y),np.nan)
        groups=range(5) if protocol=='stratified_five_fold' else sorted(set(channels))
        fold_reports=[]
        for group in groups:
            mask=fold_ids==group if protocol=='stratified_five_fold' else channels==group
            if not mask.any() or not (~mask).any():
                raise ValueError('Empty fold')
            predictions[mask], parameters=fit_and_predict(x,y,~mask,mask)
            fold_reports.append({'group':str(group),'fit_count':int((~mask).sum()),
                'evaluation':binary_metrics(y[mask],predictions[mask]),
                'parameters':parameters})
        if not np.isfinite(predictions).all():
            raise ValueError('Missing out-of-fold prediction')
        reports[protocol]={'overall':binary_metrics(y,predictions),'folds':fold_reports}
        with (args.output/f'{protocol}_predictions.csv').open('w',newline='',encoding='utf8') as stream:
            writer=csv.writer(stream)
            writer.writerow(('channel','segment_id','label','probability'))
            writer.writerows((s.channel,s.segment_id,s.anomaly,float(p)) for s,p in zip(fit,predictions))
    report={'features':FEATURE_NAMES,'fit_count':len(fit),'fit_anomalies':int(y.sum()),
        'dataset_md5':hashlib.md5(args.csv.read_bytes()).hexdigest(),
        'torch_version':torch.__version__,'numpy_version':np.__version__,
        'classifier':'standardized linear logistic, L2=0.01, fit-only class weighting',
        'selection':'fixed feature set and optimizer settings, no search',
        'scope':'Internal fitting-only exploratory evaluation. Segment labels and channels stratify or group folds but are excluded from features. Temporal independence and cross-mission transfer remain untested.',
        'results':reports}
    (args.output/'summary.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8')
    print(json.dumps({k:v['overall'] for k,v in reports.items()},indent=2))


if __name__=='__main__':
    main()
