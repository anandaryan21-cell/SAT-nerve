"""Run the fixed 60-epoch, five-seed OpsSatNet-base reproduction.

The official test partition is evaluated only after the final epoch of each
seed. ``--dry-run`` checks one training epoch without loading or evaluating it.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sat_nerve.dataset import load_segments  # noqa: E402
from sat_nerve.metrics import binary_metrics  # noqa: E402
from sat_nerve.preprocess import resample_and_standardize  # noqa: E402
from smoke_train import EXPECTED_MD5, file_md5, prepare_training_arrays  # noqa: E402

SEEDS = (42, 1, 7, 123, 2024)
EPOCHS = 60
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
POSITIVE_WEIGHT = 1273 / 321


def save_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def load_test_arrays(csv_path: Path):
    """Prepare the fixed official test partition for final-only evaluation."""
    segments = [s for s in load_segments(csv_path) if not s.is_train]
    if len(segments) != 529 or sum(s.anomaly for s in segments) != 113:
        raise ValueError("Official test partition changed")
    x = np.stack([resample_and_standardize(s.values) for s in segments])
    sensor_types = np.asarray([s.sensor_type for s in segments], dtype=np.int64)
    labels = np.asarray([s.anomaly for s in segments], dtype=np.int64)
    if x.shape != (529, 1, 256) or not np.isfinite(x).all():
        raise ValueError("Test preprocessing yielded unexpected or nonfinite inputs")
    return segments, x, sensor_types, labels


def evaluate_final(model, test_data, device: str, run_dir: Path, seed: int) -> dict:
    import torch

    segments, x, sensor_types, labels = test_data
    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.from_numpy(x), torch.from_numpy(sensor_types)),
        batch_size=128,
        shuffle=False,
    )
    model.eval()
    probabilities = []
    with torch.inference_mode():
        for batch_x, batch_type in loader:
            logits = model(batch_x.to(device), batch_type.to(device))
            probabilities.extend(torch.sigmoid(logits).cpu().tolist())
    probabilities = np.asarray(probabilities, dtype=np.float64)
    overall = binary_metrics(labels, probabilities)
    per_channel = {}
    channels = np.asarray([s.channel for s in segments])
    for channel in sorted(set(channels)):
        mask = channels == channel
        per_channel[channel] = binary_metrics(labels[mask], probabilities[mask])
    prediction_file = run_dir / f"seed_{seed}_test_predictions.csv"
    with prediction_file.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("channel", "segment_id", "anomaly", "probability"))
        for segment, probability in zip(segments, probabilities):
            writer.writerow((segment.channel, segment.segment_id, segment.anomaly, float(probability)))
    return {"overall": overall, "per_channel": per_channel, "predictions_file": prediction_file.name}


def train_seed(
    seed: int, seed_index: int, seed_count: int, train_data, test_data,
    device: str, run_dir: Path | None, dry_run: bool,
) -> dict:
    import torch
    from sat_nerve.model import OpsSatNet, count_trainable_parameters

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    x, sensor_types, targets = train_data
    dataset = torch.utils.data.TensorDataset(
        torch.from_numpy(x), torch.from_numpy(sensor_types), torch.from_numpy(targets)
    )
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True,
        generator=torch.Generator().manual_seed(seed), num_workers=0,
    )
    model = OpsSatNet("base", dropout=0.2).to(device)
    if count_trainable_parameters(model) != 257746:
        raise RuntimeError("OpsSatNet-base parameter count changed")
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=0.0)
    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(POSITIVE_WEIGHT, dtype=torch.float32, device=device)
    )
    epoch_count = 1 if dry_run else EPOCHS
    seed_start = time.perf_counter()
    epoch_records = []
    log_file = run_dir / f"seed_{seed}_epochs.jsonl" if run_dir else None
    for epoch in range(1, epoch_count + 1):
        model.train()
        epoch_start = time.perf_counter()
        learning_rate = optimizer.param_groups[0]["lr"]
        weighted_loss_total = 0.0
        sample_total = 0
        for batch_x, batch_type, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x.to(device), batch_type.to(device))
            loss = criterion(logits, batch_y.to(device))
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"Nonfinite loss at seed {seed}, epoch {epoch}")
            loss.backward()
            optimizer.step()
            weighted_loss_total += float(loss.detach().cpu()) * len(batch_y)
            sample_total += len(batch_y)
        if sample_total != 1594:
            raise RuntimeError(f"Expected 1594 training samples, got {sample_total}")
        scheduler.step()
        elapsed = time.perf_counter() - epoch_start
        record = {
            "seed": seed, "epoch": epoch, "training_loss": weighted_loss_total / sample_total,
            "learning_rate": learning_rate, "seconds": elapsed, "samples_seen": sample_total,
        }
        epoch_records.append(record)
        if log_file:
            with log_file.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record) + "\n")
        remaining = (epoch_count - epoch) * (time.perf_counter() - seed_start) / epoch
        print(
            f"seed {seed_index}/{seed_count} ({seed})  epoch {epoch:02d}/{epoch_count}  "
            f"loss {record['training_loss']:.5f}  lr {learning_rate:.6g}  "
            f"{elapsed:.1f}s  seed ETA {remaining/60:.1f}m",
            flush=True,
        )

    if dry_run:
        return {"seed": seed, "dry_run": True, "epochs": epoch_records}

    assert run_dir is not None and test_data is not None
    # Fixed-budget protocol: no validation or test-based checkpoint selection.
    checkpoint_file = run_dir / f"seed_{seed}_final.pt"
    torch.save(
        {"model_state_dict": model.state_dict(), "seed": seed, "epoch": EPOCHS,
         "dataset_md5": EXPECTED_MD5, "variant": "base"},
        checkpoint_file,
    )
    final_test = evaluate_final(model, test_data, device, run_dir, seed)
    result = {
        "seed": seed, "epochs": EPOCHS, "training_seconds": time.perf_counter() - seed_start,
        "final_training_loss": epoch_records[-1]["training_loss"],
        "checkpoint_file": checkpoint_file.name,
        "test": final_test,
    }
    save_json(run_dir / f"seed_{seed}_result.json", result)
    metrics = final_test["overall"]
    print(
        f"FINAL seed {seed}: F1 {metrics['f1']:.4f}, precision {metrics['precision']:.4f}, "
        f"recall {metrics['recall']:.4f}, FP {metrics['fp']}, FN {metrics['fn']}",
        flush=True,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "raw" / "segments.csv")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU threads; default: 4")
    parser.add_argument("--dry-run", action="store_true", help="one epoch, first seed, no test evaluation or saved weights")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    if not args.csv.is_file():
        parser.error(f"CSV not found: {args.csv}")
    source_md5 = file_md5(args.csv)
    if source_md5 != EXPECTED_MD5:
        raise SystemExit(f"Dataset checksum mismatch: {source_md5}")
    try:
        import torch
    except ImportError as exc:
        raise SystemExit('PyTorch is required. Install with: python -m pip install -e ".[train]"') from exc
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    torch.set_num_threads(args.threads)

    print("Preparing audited official training data...", flush=True)
    train_data = prepare_training_arrays(args.csv)
    test_data = None if args.dry_run else load_test_arrays(args.csv)
    run_dir = None
    if not args.dry_run:
        run_id = datetime.now(timezone.utc).strftime("opssatnet_base_%Y%m%dT%H%M%SZ")
        run_dir = ROOT / "results" / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        manifest = {
            "protocol": "five_seed_fixed_60_epoch_final_test_only",
            "paper": "https://www.mdpi.com/1424-8220/26/19/6126",
            "dataset_md5": source_md5, "seeds": SEEDS, "epochs": EPOCHS,
            "batch_size": BATCH_SIZE, "model": "OpsSatNet-base",
            "positive_weight": POSITIVE_WEIGHT, "optimizer": "AdamW",
            "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
            "scheduler": "CosineAnnealingLR", "scheduler_eta_min_assumed": 0.0,
            "normalization_epsilon_assumed": 1e-8, "threshold": 0.5,
            "device": args.device, "cpu_threads": args.threads,
            "python_version": platform.python_version(), "torch_version": torch.__version__,
            "numpy_version": np.__version__, "platform": platform.platform(),
            "cuda_runtime_version": torch.version.cuda,
        }
        save_json(run_dir / "manifest.json", manifest)
        print(f"Results directory: {run_dir}", flush=True)
    seeds = SEEDS[:1] if args.dry_run else SEEDS
    results = []
    for index, seed in enumerate(seeds, start=1):
        results.append(train_seed(seed, index, len(seeds), train_data, test_data, args.device, run_dir, args.dry_run))
    if args.dry_run:
        print("Dry run passed. No official test data was evaluated.", flush=True)
        return
    assert run_dir is not None
    f1_scores = [entry["test"]["overall"]["f1"] for entry in results]
    summary = {
        "seeds": SEEDS, "f1_by_seed": f1_scores,
        "mean_f1": statistics.mean(f1_scores),
        "sample_std_f1": statistics.stdev(f1_scores),
        "total_training_seconds": sum(entry["training_seconds"] for entry in results),
    }
    save_json(run_dir / "summary.json", summary)
    print(f"COMPLETE: mean F1 {summary['mean_f1']:.4f} +/- {summary['sample_std_f1']:.4f}", flush=True)
    print(f"Results and final checkpoints: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
