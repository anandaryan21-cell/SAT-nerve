"""Joint fresh-initialization signal/evidence model development validation."""
import argparse
import csv
import hashlib
import json
import platform
import random
import subprocess
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from sat_nerve.proposed_model import ProposedOpsSatNet, MODEL_CONFIG
from sat_nerve.proposed_data import prepare_partitions, EXPECTED_MD5
from sat_nerve.metrics import binary_metrics

SEEDS = (42, 1, 7, 123, 2024)
EPOCHS = 60


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def source_hashes():
    files = sorted((ROOT / 'src/sat_nerve').glob('*.py')) + [Path(__file__).resolve()]
    return {str(p.relative_to(ROOT)).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def current_commit():
    try:
        result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                capture_output=True, text=True, check=False)
    except OSError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def loader_for(arrays, seed, *, shuffle, batch_size=64):
    tensors = [torch.from_numpy(arrays[k]) for k in ('signal', 'sensor_type', 'evidence', 'label')]
    return torch.utils.data.DataLoader(torch.utils.data.TensorDataset(*tensors), batch_size=batch_size,
                                      shuffle=shuffle, num_workers=0, drop_last=False,
                                      generator=torch.Generator().manual_seed(seed))


def evaluate(model, segments, arrays, device):
    model.eval()
    probabilities = []
    with torch.inference_mode():
        for x, types, evidence, _ in loader_for(arrays, 0, shuffle=False, batch_size=128):
            probabilities.extend(model.predict_proba(x.to(device), types.to(device), evidence.to(device)).cpu().tolist())
    labels = arrays['label'].astype(np.int64)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    channels = np.asarray([s.channel for s in segments])
    return probabilities, dict(overall=binary_metrics(labels, probabilities), per_channel={
        channel: binary_metrics(labels[channels == channel], probabilities[channels == channel])
        for channel in sorted(set(channels))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--csv', type=Path, required=True)
    parser.add_argument('--split', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), required=True)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--smoke-only', action='store_true', help='Two fit-only batches; no scoring/checkpoint; discard weights')
    args = parser.parse_args()
    if args.threads < 1 or args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('Invalid threads or unavailable CUDA')
    torch.set_num_threads(args.threads)
    split, fit, validation, fa, va, scaler = prepare_partitions(args.csv, args.split, include_validation=not args.smoke_only)
    parameter_count = sum(p.numel() for p in ProposedOpsSatNet().parameters() if p.requires_grad)
    if parameter_count != 258706:
        raise RuntimeError(f'Extended model parameter mismatch: {parameter_count}')
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1019/256, dtype=torch.float32, device=args.device))
    if args.smoke_only:
        seed_everything(42)
        model = ProposedOpsSatNet().to(args.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
        initial = model.blocks[0].conv1.weight.detach().clone()
        losses = []
        for i, (x, types, ev, labels) in enumerate(loader_for(fa, 42, shuffle=True)):
            optimizer.zero_grad(set_to_none=True)
            logits = model(x.to(args.device), types.to(args.device), ev.to(args.device))
            loss = criterion(logits, labels.to(args.device))
            loss.backward()
            assert torch.isfinite(logits).all() and torch.isfinite(loss)
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            assert model.blocks[0].conv1.weight.grad.abs().sum() > 0
            assert model.classifier1.weight.grad[:, 128:].abs().sum() > 0
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            print(f'FIT-ONLY SMOKE batch {i+1}: loss {losses[-1]:.6f}', flush=True)
            if i == 1:
                break
        assert not torch.equal(initial, model.blocks[0].conv1.weight.detach())
        save_json(ROOT / 'smoke_report.json', dict(kind='two_fit_only_steps_weights_discarded',
                  losses=losses, parameters=parameter_count, validation_scored=False,
                  fit_count=1275, scaler_fit_count=scaler.fit_count, gradients_backbone_and_head=True))
        print('Smoke passed. Weights discarded; no validation scoring or checkpoint.', flush=True)
        return

    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    run = ROOT / 'results' / f'extended_validation_{stamp}'
    run.mkdir(parents=True, exist_ok=False)
    split_hash = hashlib.sha256(args.split.read_bytes()).hexdigest()
    save_json(run / 'feature_scaler.json', scaler.to_dict())
    manifest = dict(protocol='joint_signal_15_evidence_five_seed_final_epoch_validation_v1',
                    starting_commit=current_commit(), dataset_md5=EXPECTED_MD5,
                    split_sha256=split_hash, split_selection_seed=2027, fit_count=1275, validation_count=319,
                    fit_normal=1019, fit_anomaly=256, validation_normal=254, validation_anomaly=65,
                    seeds=list(SEEDS), epochs=60, batch_size=64, drop_last=False,
                    optimizer='AdamW', learning_rate=.001, weight_decay=.0001,
                    betas=[.9,.999], optimizer_epsilon=1e-8, positive_weight=1019/256,
                    scheduler='CosineAnnealingLR', scheduler_t_max=60, scheduler_eta_min=0., scheduler_step='after_epoch',
                    threshold=.5, model_config=MODEL_CONFIG, feature_scaler='feature_scaler.json',
                    feature_scaler_sha256=hashlib.sha256((run/'feature_scaler.json').read_bytes()).hexdigest(),
                    initialization='fresh per seed; no pretrained weights or resume', source_hashes=source_hashes(),
                    device=args.device, threads=args.threads, python=platform.python_version(),
                    torch=torch.__version__, numpy=np.__version__, cuda_runtime=torch.version.cuda,
                    validation_scoring='Only once after epoch 60 for each seed; no selection')
    save_json(run / 'manifest.json', manifest)
    print(f'RUN DIRECTORY: {run}', flush=True)
    global_start = time.perf_counter()
    results = []
    for seed_index, seed in enumerate(SEEDS):
        seed_everything(seed)
        model = ProposedOpsSatNet().to(args.device)
        assert sum(p.numel() for p in model.parameters()) == 258706
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60, eta_min=0.)
        loader = loader_for(fa, seed, shuffle=True)
        for epoch in range(1,61):
            start = time.perf_counter()
            model.train()
            total = 0.
            samples = batches = 0
            lr = optimizer.param_groups[0]['lr']
            for x, types, evidence, labels in loader:
                optimizer.zero_grad(set_to_none=True)
                logits = model(x.to(args.device), types.to(args.device), evidence.to(args.device))
                loss = criterion(logits, labels.to(args.device))
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(f'Nonfinite fit loss: seed {seed}, epoch {epoch}')
                loss.backward()
                optimizer.step()
                total += float(loss.detach().cpu()) * len(labels)
                samples += len(labels)
                batches += 1
            assert samples == 1275 and batches == 20
            scheduler.step()
            elapsed = time.perf_counter() - start
            completed = seed_index*60 + epoch
            remaining = (300-completed)*(time.perf_counter()-global_start)/completed
            record = dict(seed=seed, epoch=epoch, fit_loss=total/samples, learning_rate=lr,
                          seconds=elapsed, samples=samples, batches=batches)
            with (run/f'seed_{seed}_epochs.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(record)+'\n')
            print(f'seed {seed} epoch {epoch:02d}/60: fit loss {total/samples:.6f} | {elapsed:.3f}s | elapsed {time.perf_counter()-global_start:.1f}s | remaining {remaining:.1f}s', flush=True)
        checkpoint = dict(schema='extended_opssatnet_v1', model_state_dict=model.state_dict(),
                          model_config=MODEL_CONFIG, feature_scaler=scaler.to_dict(), seed=seed, epoch=60,
                          dataset_md5=EXPECTED_MD5, split_sha256=split_hash, threshold=.5,
                          source_hashes=manifest['source_hashes'])
        torch.save(checkpoint, run/f'seed_{seed}_final.pt')
        probabilities, metrics = evaluate(model, validation, va, args.device)
        with (run/f'seed_{seed}_validation_predictions.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.writer(stream)
            writer.writerow(['channel','segment_id','anomaly','probability'])
            writer.writerows((s.channel,s.segment_id,s.anomaly,float(p)) for s,p in zip(validation,probabilities))
        save_json(run/f'seed_{seed}_metrics.json', dict(seed=seed,epoch=60,**metrics))
        results.append(dict(seed=seed,**metrics['overall']))
        print(f'VALIDATION seed {seed}: F1 {metrics["overall"]["f1"]:.6f}, FP {metrics["overall"]["fp"]}, FN {metrics["overall"]["fn"]}', flush=True)
    keys=['precision','recall','f1','mcc','auc_roc','average_precision','fp','fn']
    summary=dict(seeds=list(SEEDS),per_seed=results,aggregates={key:dict(mean=statistics.mean(r[key] for r in results),
                 sample_sd=statistics.stdev(r[key] for r in results)) for key in keys},
                 elapsed_seconds=time.perf_counter()-global_start,scope='Exploratory training-derived model development validation; no official test or external data')
    save_json(run/'summary.json',summary)
    print(f'COMPLETE: F1 {summary["aggregates"]["f1"]["mean"]:.6f} +/- {summary["aggregates"]["f1"]["sample_sd"]:.6f}; {run}',flush=True)


if __name__ == '__main__':
    main()
