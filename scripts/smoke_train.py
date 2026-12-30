"""Exercise the real training data and one or more optimizer steps.

This is an integration check, not the 60-epoch paper reproduction. It never
loads official test samples into the training tensors or reports test metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sat_nerve.dataset import load_segments  # noqa: E402
from sat_nerve.preprocess import resample_and_standardize  # noqa: E402

EXPECTED_MD5 = "72f109630abb933a386106897a631188"


def prepare_training_arrays(csv_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return only the official training segments, preserving their labels."""
    segments = load_segments(csv_path)
    counts = Counter((s.is_train, s.anomaly) for s in segments)
    expected = {(True, 0): 1273, (True, 1): 321, (False, 0): 416, (False, 1): 113}
    if len(segments) != 2123 or counts != expected:
        raise ValueError(f"Official split/class counts changed: {counts}")
    training = [s for s in segments if s.is_train]
    x = np.stack([resample_and_standardize(s.values) for s in training])
    sensor_types = np.asarray([s.sensor_type for s in training], dtype=np.int64)
    targets = np.asarray([s.anomaly for s in training], dtype=np.float32)
    if x.shape != (1594, 1, 256) or not np.isfinite(x).all():
        raise ValueError("Preprocessed training inputs have an unexpected shape or nonfinite values")
    return x, sensor_types, targets


def file_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "raw" / "segments.csv")
    parser.add_argument("--batches", type=int, default=2, help="optimizer steps; default: 2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "smoke_train.json")
    args = parser.parse_args()
    if args.batches < 1 or args.batches > 25:
        parser.error("--batches must be between 1 and 25; this script is only a smoke run")
    if not args.csv.is_file():
        parser.error(f"CSV not found: {args.csv}; run scripts/download_data.py first")
    source_md5 = file_md5(args.csv)
    if source_md5 != EXPECTED_MD5:
        raise SystemExit(f"Dataset MD5 mismatch: {source_md5}")

    try:
        import torch
    except ImportError as exc:
        raise SystemExit('PyTorch is required. Install with: python -m pip install -e ".[train]"') from exc
    from sat_nerve.model import OpsSatNet, count_trainable_parameters

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but unavailable")
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    x, sensor_types, targets = prepare_training_arrays(args.csv)
    dataset = torch.utils.data.TensorDataset(
        torch.from_numpy(x), torch.from_numpy(sensor_types), torch.from_numpy(targets)
    )
    generator = torch.Generator().manual_seed(args.seed)
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True, generator=generator)
    model = OpsSatNet("base").to(device)
    parameters = count_trainable_parameters(model)
    if parameters != 257746:
        raise RuntimeError(f"Unexpected base parameter count: {parameters}")
    initial_weight = next(model.parameters()).detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    positive_weight = 1273 / 321
    criterion = torch.nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(positive_weight, dtype=torch.float32, device=device)
    )
    model.train()
    losses = []
    samples_seen = 0
    for batch_number, (batch_x, batch_type, batch_y) in enumerate(loader, start=1):
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch_x.to(device), batch_type.to(device))
        loss = criterion(logits, batch_y.to(device))
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"Nonfinite loss in batch {batch_number}")
        loss.backward()
        if any(p.grad is None or not bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
            raise RuntimeError(f"Missing or nonfinite gradient in batch {batch_number}")
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        samples_seen += len(batch_y)
        print(f"batch {batch_number}: weighted BCE {losses[-1]:.6f}")
        if batch_number >= args.batches:
            break
    if not losses or not math.isfinite(losses[-1]):
        raise RuntimeError("Smoke run did not complete a finite optimizer step")
    if torch.equal(initial_weight, next(model.parameters()).detach()):
        raise RuntimeError("The first model weight did not change after optimization")

    report = {
        "kind": "training_smoke_check_not_paper_result",
        "dataset_md5": source_md5,
        "official_training_segments": 1594,
        "official_test_segments_used": 0,
        "train_normal": 1273,
        "train_anomaly": 321,
        "model": "OpsSatNet-base",
        "trainable_parameters": parameters,
        "seed": args.seed,
        "device": device,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "cuda_runtime_version": torch.version.cuda,
        "batch_size": 64,
        "optimizer_samples_seen": samples_seen,
        "optimizer": "AdamW",
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "positive_weight": positive_weight,
        "normalization_epsilon_provisional": 1e-8,
        "batch_losses": losses,
        "weights_changed": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Smoke check passed; report: {args.output}")


if __name__ == "__main__":
    main()
