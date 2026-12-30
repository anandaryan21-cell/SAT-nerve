"""Train the unchanged OpsSatNet-base on fit data, score training-only validation.

No official test segment is loaded into the training or validation tensors.
Use --dry-run for one seed/epoch and no saved artifacts. Full mode runs the
paper's five seeds and 60 epochs, saving final validation predictions.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sat_nerve.dataset import load_segments  # noqa: E402
from sat_nerve.metrics import binary_metrics  # noqa: E402
from sat_nerve.preprocess import resample_and_standardize  # noqa: E402
from sat_nerve.validation import segment_key  # noqa: E402
from train_baseline import (  # noqa: E402
    BATCH_SIZE, EPOCHS, LEARNING_RATE, SEEDS, WEIGHT_DECAY,
    save_json,
)

EXPECTED_MD5 = "72f109630abb933a386106897a631188"


def md5_file(path):
    digest = hashlib.md5()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def arrays_for(segments):
    x = np.stack([resample_and_standardize(s.values) for s in segments])
    types = np.asarray([s.sensor_type for s in segments], dtype=np.int64)
    labels = np.asarray([s.anomaly for s in segments], dtype=np.float32)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite preprocessed data")
    return x, types, labels


def load_partition(csv_path, split_path):
    if md5_file(csv_path) != EXPECTED_MD5:
        raise ValueError("Dataset checksum mismatch")
    manifest = json.loads(split_path.read_text(encoding="utf-8"))
    if manifest.get("protocol") != "train_only_stratified_channel_label_v1":
        raise ValueError("Unknown validation split protocol")
    if manifest.get("dataset_md5") != EXPECTED_MD5:
        raise ValueError("Split manifest dataset checksum mismatch")
    segments = load_segments(csv_path)
    counts = Counter((s.is_train, s.anomaly) for s in segments)
    expected = {(True, 0): 1273, (True, 1): 321, (False, 0): 416, (False, 1): 113}
    if counts != expected or len(segments) != 2123:
        raise ValueError("Official dataset counts changed")
    training = {segment_key(s): s for s in segments if s.is_train}
    fit_keys = [tuple(pair) for pair in manifest["fit_keys"]]
    val_keys = [tuple(pair) for pair in manifest["validation_keys"]]
    if len(set(fit_keys)) != len(fit_keys) or len(set(val_keys)) != len(val_keys):
        raise ValueError("Duplicate key in validation manifest")
    if set(fit_keys) & set(val_keys) or set(fit_keys) | set(val_keys) != set(training):
        raise ValueError("Manifest does not partition official training only")
    fit = [training[key] for key in fit_keys]
    validation = [training[key] for key in val_keys]
    if (len(fit), len(validation), sum(s.anomaly for s in validation)) != (1275, 319, 65):
        raise ValueError("Unexpected fit/validation membership counts")
    return manifest, fit, validation


def evaluate(model, val, val_arrays, device):
    import torch

    x, types, labels = val_arrays
    dataset = torch.utils.data.TensorDataset(torch.from_numpy(x), torch.from_numpy(types))
    loader = torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=False)
    model.eval()
    probabilities = []
    with torch.inference_mode():
        for batch_x, batch_type in loader:
            probabilities.extend(torch.sigmoid(model(batch_x.to(device), batch_type.to(device))).cpu().tolist())
    probabilities = np.asarray(probabilities, dtype=np.float64)
    metrics = binary_metrics(labels.astype(np.int64), probabilities)
    channels = np.asarray([s.channel for s in val])
    per_channel = {
        channel: binary_metrics(labels[channels == channel].astype(np.int64), probabilities[channels == channel])
        for channel in sorted(set(channels))
    }
    return probabilities, metrics, per_channel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "raw" / "segments.csv")
    parser.add_argument("--split", type=Path, default=ROOT / "results" / "model_validation_split_2027.json")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    import torch
    from sat_nerve.model import OpsSatNet, count_trainable_parameters

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    torch.set_num_threads(args.threads)
    manifest, fit, val = load_partition(args.csv, args.split)
    fit_arrays, val_arrays = arrays_for(fit), arrays_for(val)
    fit_normal = len(fit) - sum(s.anomaly for s in fit)
    fit_anomaly = sum(s.anomaly for s in fit)
    positive_weight = fit_normal / fit_anomaly
    run_dir = None
    if not args.dry_run:
        run_dir = ROOT / "results" / datetime.now(timezone.utc).strftime("model_validation_%Y%m%dT%H%M%SZ")
        run_dir.mkdir(parents=True, exist_ok=False)
        save_json(run_dir / "manifest.json", {
            "protocol": "five_seed_60_epoch_training_only_validation",
            "dataset_md5": EXPECTED_MD5,
            "split_sha256": hashlib.sha256(args.split.read_bytes()).hexdigest(),
            "split_selection_seed": manifest["selection_seed"],
            "fit_count": len(fit), "validation_count": len(val),
            "positive_weight_fit_only": positive_weight,
            "seeds": SEEDS, "epochs": EPOCHS, "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
            "device": args.device, "torch_version": torch.__version__,
        })

    records = []
    seeds = SEEDS[:1] if args.dry_run else SEEDS
    for seed in seeds:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        model = OpsSatNet("base", dropout=0.2).to(args.device)
        if count_trainable_parameters(model) != 257746:
            raise RuntimeError("Unexpected model parameter count")
        x, types, labels = fit_arrays
        dataset = torch.utils.data.TensorDataset(torch.from_numpy(x), torch.from_numpy(types), torch.from_numpy(labels))
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=BATCH_SIZE, shuffle=True,
            generator=torch.Generator().manual_seed(seed), num_workers=0,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=0.0)
        criterion = torch.nn.BCEWithLogitsLoss(
            pos_weight=torch.tensor(positive_weight, dtype=torch.float32, device=args.device)
        )
        for epoch in range(1, (1 if args.dry_run else EPOCHS) + 1):
            model.train()
            total_loss = 0.0
            for batch_x, batch_type, batch_y in loader:
                optimizer.zero_grad(set_to_none=True)
                logits = model(batch_x.to(args.device), batch_type.to(args.device))
                loss = criterion(logits, batch_y.to(args.device))
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError(f"Nonfinite training loss: seed {seed}, epoch {epoch}")
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach().cpu()) * len(batch_y)
            scheduler.step()
            print(f"seed {seed} epoch {epoch:02d}/{EPOCHS}: fit loss {total_loss / len(fit):.5f}", flush=True)
        if args.dry_run:
            print("Dry run passed: one fit epoch, no validation scoring or saved result.")
            return

        probabilities, metrics, per_channel = evaluate(model, val, val_arrays, args.device)
        assert run_dir is not None
        with (run_dir / f"seed_{seed}_validation_predictions.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("channel", "segment_id", "anomaly", "probability"))
            for segment, probability in zip(val, probabilities):
                writer.writerow((segment.channel, segment.segment_id, segment.anomaly, float(probability)))
        torch.save({
            "model_state_dict": model.state_dict(), "seed": seed, "epoch": EPOCHS,
            "dataset_md5": EXPECTED_MD5, "split_sha256": hashlib.sha256(args.split.read_bytes()).hexdigest(),
            "variant": "base",
        }, run_dir / f"seed_{seed}_fit_final.pt")
        save_json(run_dir / f"seed_{seed}_validation_metrics.json", {"overall": metrics, "per_channel": per_channel})
        records.append({"seed": seed, **metrics})
        print(f"VALIDATION seed {seed}: F1 {metrics['f1']:.4f}, FP {metrics['fp']}, FN {metrics['fn']}", flush=True)
    save_json(run_dir / "summary.json", {
        "seeds": list(seeds),
        "mean_f1": statistics.mean(r["f1"] for r in records),
        "sample_sd_f1": statistics.stdev(r["f1"] for r in records),
        "per_seed": records,
    })
    print(f"Complete validation run: {run_dir}")


if __name__ == "__main__":
    main()
