# SAT-nerve handoff

Updated: 2027-01-02.

## Goal and current stage

Reproduce the published OpsSatNet-base anomaly detector on the official OPSSAT-AD v2 split, then test an alarm-quality improvement and build an open-source satellite telemetry monitoring chip. Later hardware comparisons will include unprotected, full TMR, selective protection, and selective protection with internal self-check. A later full five-seed, 60-epoch GPU experiment was completed and independently audited. Its mean F1 was 0.949464 versus the paper's 0.960. The author code is still unavailable, and no alarm-improvement or chip result has been produced. Older benchmark notes below describe the stage before this full run.

## What is complete

- The official `segments.csv` was previously audited: 2,123 segments across nine channels; training 1,273 normal and 321 anomalous; test 416 normal and 113 anomalous. Its MD5 is `72f109630abb933a386106897a631188`. `anomaly`, not the text `label`, is the binary target.
- `src/sat_nerve/dataset.py` reads the official split and sensor type; `preprocess.py` resamples to 256 positions and normalizes each segment. `scripts/download_data.py` and `scripts/check_dataset.py` make the input check repeatable. The raw CSV stays out of Git.
- `src/sat_nerve/model.py` independently implements the paper's base and tiny architectures. The base has 257,746 trainable parameters and tiny has 16,298 by independent formula. `docs/model_assumptions.md` records what is directly specified and what had to be inferred.
- `scripts/smoke_train.py` prepares the verified official training data and checks two real-data optimizer steps. It passed on this computer with CPU-only PyTorch 2.5.1 and NumPy 1.26.4. Its batch losses were 1.071672 and 1.074667; the initial model weight changed.
- All seven tests passed in the isolated benchmark environment, including the three PyTorch model tests and two ranking-metric tests.
- `scripts/train_baseline.py` now runs the paper's five seeds for 60 epochs each with live progress and final-only test evaluation. Its one-epoch `--dry-run` passed on the real training partition (loss 0.55336, 12.8 seconds); no official test data was evaluated in that check. Synthetic final-evaluation data exercised the metrics and prediction export path. The later full run is complete.

- A channel/label-stratified 2027-seed development split has been generated from only official training data: 1,275 fit (256 anomalies) and 319 validation (65 anomalies). `scripts/train_model_validation.py --dry-run` completed one CPU fit epoch, loss 0.58678, with no validation scoring or saved result. The five-seed validation run is complete. See [results](docs/validation_results.md). See `docs/model_validation_protocol.md`.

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

1. Keep the audited five-seed baseline and its assumptions frozen. If the authors provide code/configuration, check license and exact differences before attempting an unchanged-protocol rerun.
2. The recurring-error investigation is complete. See docs/error_investigation.md and its plots. Local waveform probes are complete. See docs/feature_probe_report.md. The post-peak bump strongly drives false alarm 1098. Other cases remain unresolved. The fitting-only bump study is complete. See docs/fitting_bump_report.md. Features overlap across labels. Next evaluate a joint verifier with fitting-only internal splits and detector predictions from excluded examples.
3. Implement and ablate candidate calibration and compact evidence verification. A rule fitted on validation labels needs a separate calibration sub-split or out-of-fold evaluation. Compare false alarms at matched recall before choosing a compact quantized detector for hardware.
4. Implement selective protection and internal self-check in RTL; compare unprotected, full TMR, selective, and selective+self-check circuits. Measure physical area, timing, energy and injected-fault detection. See `docs/SAT-nerve_Guard_Paper_Architecture_and_Proposed_Chip.pdf` for the architecture and decision gates.

Primary paper: <https://www.mdpi.com/1424-8220/26/19/6126>. Dataset: <https://zenodo.org/records/15108715>. Contest: <https://smacd-conference.org/authors/open-source-design-challenge>.

## Generic evidence experiment

The 15-feature linear auxiliary detector has completed fitting-only internal evaluation. Five-fold F1 0.8828 and channel-holdout F1 0.8528. All ten tests passed. See docs/auxiliary_evidence_report.md. Combined CNN/verifier benefits require matched predictions from folds excluding each evaluated example. Generalization to external missions remains untested.

## External datasets reserved for validation

Read AGENTS.md and docs/external_validation.md. Explicit user approval is required before any training or fitted adaptation on ESA-ADB or SMAP, including files originally named train. SMAP is downloaded and hash-verified. ESA full archives are still downloading with resumable ranges. See ../external_validation/esa_adb_15237121/DOWNLOAD_PROGRESS.json and the final DOWNLOAD_MANIFEST.json. Training on either external dataset has not been authorized.

## Extended model review

The remote joint CNN/evidence experiment is complete and locally audited. See docs/extended_model_validation_review.md and docs/extended_model_local_audit.json. Mean validation F1 increased from 0.93030 to 0.94611, with all four persistent errors unresolved. Two seeds have lower F1. The reviewed extended source is integrated as proposed_model.py and proposed_data.py with train_proposed_validation.py. Both sets of five checkpoints are preserved under separate ignored checkpoints directories. See docs/model_versions.md. Fifteen tests and checkpoint restoration checks passed. External datasets remain validation only.

## Agreed open-source toolchain

Apply docs/open_source_flow.md and AGENTS.md to all project tasks. The agreed flow covers Python/PyTorch/NumPy, SystemVerilog, Verilator/cocotb, Yosys, OpenROAD-flow-scripts, OpenSTA/OpenRCX, KLayout and the pinned IHP PDK. License/version checks include all supporting IP and libraries. Existing GPU runs use CUDA and require explicit disclosure. An open-source CPU reproduction path must be tested. Hardware stages and Make targets remain planned.
