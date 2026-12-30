# Model development protocol

The goal of this stage is to improve alarm quality while keeping the published OpsSatNet-base reproduction unchanged. The official OPSSAT-AD test partition has already been evaluated for the paper reproduction. It must not be used to choose new features, thresholds, checkpoints, or calibration rules.

## Fixed development partition

`scripts/make_model_validation_split.py` verifies the official dataset MD5 and partitions **only** the 1,594 official training segments. It ranks segments with SHA-256 of a fixed seed (2027), channel, and segment ID within each channel/label stratum. The resulting split is **1,275 fit segments (256 anomalies)** and **319 validation segments (65 anomalies)**. The JSON manifest records exact membership and is written to the ignored `results/` folder. No official test ID is exported.

The split keeps both labels in each stratum with at least two samples, but some channel/label groups have only two or three members; per-channel validation estimates can be unstable. The official dataset split is not a chronological mission holdout, so this validation result cannot establish cross-time or cross-mission performance.

## Reproducible commands

Run from the repository root after installing `.[train]` and downloading/verifying `data/raw/segments.csv`:

```powershell
python scripts/make_model_validation_split.py
python -u scripts/train_model_validation.py --dry-run
python -u scripts/train_model_validation.py --device cuda --threads 4
```

Use `--device cpu` if no CUDA GPU is available. The full run trains the **unchanged** OpsSatNet-base architecture for 60 epochs at each of the paper's five seeds, with positive-class weight recomputed from the fit portion only. It scores only the 319 validation segments at the final epoch and saves predictions, metrics, and final fit checkpoints under an ignored `results/model_validation_<UTC>/` directory. `--dry-run` trains one epoch without scoring validation or saving weights. This is a model-development baseline, **not** a rerun of the paper's 1,594/529 protocol, so its F1 must not be presented as a direct reproduction number.

## Choosing an improvement

Compare every proposed alarm block against the same baseline predictions, split, seeds, and recall target. Report false positives, false negatives, precision, recall, F1, and calibration; show channel-level counts and uncertainty. A threshold fitted on validation cannot be fairly evaluated on those same validation labels. A calibration sub-split or out-of-fold predictions are required for that study. Freeze the final rule before evaluation on any external mission dataset.

ESA-ADB and NASA SMAP are planned external datasets. Their sensor types, window definitions, and label semantics differ from OPSSAT-AD; define those adapters and any transfer-training protocol before looking at external results. Keep transfer-trained experiments separate from frozen-model generalization claims.
