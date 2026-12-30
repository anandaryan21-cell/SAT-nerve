# SAT-nerve handoff

Updated: 2026-12-30.

## Goal and current stage

Reproduce the published OpsSatNet-base anomaly detector on the official OPSSAT-AD v2 split, then test an alarm-quality improvement and build an open-source satellite telemetry monitoring chip. Later hardware comparisons will include unprotected, full TMR, selective protection, and selective protection with internal self-check. A two-step smoke run and two timed training epochs completed on CPU; their weights were discarded. No 60-epoch paper run or hardware build has been completed.

## What is complete

- The official `segments.csv` was previously audited: 2,123 segments across nine channels; training 1,273 normal and 321 anomalous; test 416 normal and 113 anomalous. Its MD5 is `72f109630abb933a386106897a631188`. `anomaly`, not the text `label`, is the binary target.
- `src/sat_nerve/dataset.py` reads the official split and sensor type; `preprocess.py` resamples to 256 positions and normalizes each segment. `scripts/download_data.py` and `scripts/check_dataset.py` make the input check repeatable. The raw CSV stays out of Git.
- `src/sat_nerve/model.py` independently implements the paper's base and tiny architectures. The base has 257,746 trainable parameters and tiny has 16,298 by independent formula. `docs/model_assumptions.md` records what is directly specified and what had to be inferred.
- `scripts/smoke_train.py` prepares the verified official training data and checks two real-data optimizer steps. It passed on this computer with CPU-only PyTorch 2.5.1 and NumPy 1.26.4. Its batch losses were 1.071672 and 1.074667; the initial model weight changed.
- All seven tests passed in the isolated benchmark environment, including the three PyTorch model tests and two ranking-metric tests.
- `scripts/train_baseline.py` now runs the paper's five seeds for 60 epochs each with live progress and final-only test evaluation. Its one-epoch `--dry-run` passed on the real training partition (loss 0.55336, 12.8 seconds); no official test data was evaluated in that check. Synthetic final-evaluation data exercised the metrics and prediction export path. The full run has not started.

## Important decisions

- Train OpsSatNet-base first. Use the official 1,594/529 train/test segment split, final epoch, and 0.5 threshold for paper reproduction. Do not tune on the test split. The five reported seeds are `42, 1, 7, 123, 2024`.
- The model returns logits for `BCEWithLogitsLoss`; `predict_proba` applies sigmoid. Its classifier hidden width is inferred as half the backbone width because that reproduces both published parameter totals. The classifier activation/dropout order and normalization epsilon are unresolved paper details, not verified author code.
- The full FP32 base is a software reference. Chip feasibility, including storage, buffers, padframe, protection, area and power, must be estimated before committing to RTL.
- Keep raw data, checkpoints, and generated results out of Git. Use open-source tools for the later RTL-to-GDS flow.

## Files changed in this step

- Added `src/sat_nerve/model.py`, `tests/test_model.py`, and `docs/model_assumptions.md`.
- Updated `pyproject.toml` with the optional `train` dependency (`torch==2.5.1`) and updated `README.md` with the model status and commands.
- Added this repository handoff so a Git clone contains the continuation guide.
- Added `scripts/smoke_train.py` and its commands to `README.md` in the follow-up step.
- Added `scripts/train_baseline.py`, `src/sat_nerve/metrics.py`, and `tests/test_metrics.py` for the full fixed-budget experiment, plus run instructions and the cosine-schedule assumption.

## Commands and observed checks

This laptop has an Intel i5-10210U (4 cores/8 threads), 8 GB RAM, and a GeForce MX250 (2 GB). The isolated CPU-only environment is under `iscas/work/sat-nerve-bench-venv/`; KiCad's Python installation was not changed. With that environment, `python -m unittest discover -s tests -v` passed all five tests. `scripts/smoke_train.py` passed on the audited local CSV. A separate two-epoch CPU benchmark of the full 1,594-segment training set, batch size 64 (25 batches/epoch), measured **13.272 and 12.941 seconds/epoch**, with data preparation taking 1.968 seconds. At this rate, 60 epochs project to about 13 minutes per seed and 65 minutes for five seeds, plus startup, final evaluation, and possible sustained thermal slowdown. This is a measured estimate, not a completed reproduction or published-F1 match. The benchmark did not use the GPU.

On a training computer with Python 3.11+:

```powershell
python -m pip install -e ".[train]"
python scripts/download_data.py
python scripts/check_dataset.py
python -m unittest discover -s tests -v
```

## Unresolved issues and exact next steps

1. In a VS Code PowerShell terminal, `cd 'C:\Users\aryan\OneDrive\Desktop\gobhi\smacd\SAT-nerve'`, then run `& 'C:\Users\aryan\OneDrive\Desktop\iscas\work\sat-nerve-bench-venv\Scripts\python.exe' -u scripts\train_baseline.py --csv '..\opssat_baseline\data\segments.csv' --device cpu --threads 4`. Keep the terminal running. It prints every epoch and saves each seed's final checkpoint and result under the printed `results/` directory.
2. After completion, inspect `summary.json`, each `seed_*_result.json`, and false positive/false negative examples. Compare the reported mean F1, but state unresolved implementation differences. Do not modify architecture or threshold based on official test results; future improvement experiments need a training-derived validation split.
3. Choose a chip-sized model and proceed to protection and hardware experiments only after baseline analysis.

Primary paper: <https://www.mdpi.com/1424-8220/26/19/6126>. Dataset: <https://zenodo.org/records/15108715>. Contest: <https://smacd-conference.org/authors/open-source-design-challenge>.
