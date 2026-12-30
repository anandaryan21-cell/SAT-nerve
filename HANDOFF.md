# SAT-nerve handoff

Updated: 2026-12-30.

## Goal and current stage

Reproduce the published OpsSatNet-base anomaly detector on the official OPSSAT-AD v2 split, then test an alarm-quality improvement and build an open-source satellite telemetry monitoring chip. Later hardware comparisons will include unprotected, full TMR, selective protection, and selective protection with internal self-check. A two-step smoke run and two timed training epochs completed on CPU; their weights were discarded. No 60-epoch paper run or hardware build has been completed.

## What is complete

- The official `segments.csv` was previously audited: 2,123 segments across nine channels; training 1,273 normal and 321 anomalous; test 416 normal and 113 anomalous. Its MD5 is `72f109630abb933a386106897a631188`. `anomaly`, not the text `label`, is the binary target.
- `src/sat_nerve/dataset.py` reads the official split and sensor type; `preprocess.py` resamples to 256 positions and normalizes each segment. `scripts/download_data.py` and `scripts/check_dataset.py` make the input check repeatable. The raw CSV stays out of Git.
- `src/sat_nerve/model.py` independently implements the paper's base and tiny architectures. The base has 257,746 trainable parameters and tiny has 16,298 by independent formula. `docs/model_assumptions.md` records what is directly specified and what had to be inferred.
- `scripts/smoke_train.py` prepares the verified official training data and checks two real-data optimizer steps. It passed on this computer with CPU-only PyTorch 2.5.1 and NumPy 1.26.4. Its batch losses were 1.071672 and 1.074667; the initial model weight changed.
- All five tests passed in the isolated benchmark environment, including the three PyTorch model tests (parameter totals, forward/attention shapes, and backward gradients).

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

1. Implement the full paper training runner: AdamW, batch 64, 60 epochs, cosine learning rate from 0.001, weight decay 0.0001, positive class weight `1273/321`, dropout 0.2. Save config, final checkpoint, and epoch logs. Document the paper's unspecified cosine floor and preprocessing epsilon.
2. Run the five predeclared seeds here or on a stronger computer and evaluate final epochs once on the untouched official test set at threshold 0.5. Save confusion matrices, F1, precision, recall, and per-channel errors. Compare the reported mean F1, but state any unresolved implementation differences.
3. Only then create a validation split from training for the alarm improvement, keeping the original baseline under the same development protocol. Choose a chip-sized model and proceed to protection and hardware experiments.

Primary paper: <https://www.mdpi.com/1424-8220/26/19/6126>. Dataset: <https://zenodo.org/records/15108715>. Contest: <https://smacd-conference.org/authors/open-source-design-challenge>.
