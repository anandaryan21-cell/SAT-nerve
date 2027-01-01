# SAT-nerve

Open-source reproduction of OpsSatNet-base on OPSSAT-AD, followed by a hardware implementation and protection study for the SMACD 2027 Open-Source Design Challenge. **Current stage: an independently audited five-seed, 60-epoch baseline run is complete; alarm improvements and chip hardware are proposals, not measured results.**

## Repository map

- `src/sat_nerve/dataset.py`: segment loader, 0/1 target, official split and sensor-type mapping.
- `src/sat_nerve/preprocess.py`: sample-index interpolation to 256 positions and instance normalization.
- `src/sat_nerve/model.py`: independent PyTorch implementation of OpsSatNet-base and tiny.
- `docs/model_assumptions.md`: paper details, parameter accounting, and explicit assumptions.
- `docs/model_validation_protocol.md`: fixed training-only split, run commands, and improvement-evaluation rules.
- `src/sat_nerve/validation.py`: deterministic channel/label-stratified split.
- `scripts/make_model_validation_split.py` and `scripts/train_model_validation.py`: generate the split and train the unchanged model for development validation.
- `docs/SAT-nerve_Guard_Paper_Architecture_and_Proposed_Chip.pdf`: published block diagram, proposed circuit, and next-step decision gates.
- `docs/generate_guard_diagram.py`: editable ReportLab source for the diagram PDF.
- `scripts/download_data.py`: public Zenodo v2 download with checksum verification.
- `scripts/check_dataset.py`: check the split against the paper.
- `scripts/smoke_train.py`: two real-data optimizer steps on the official training partition, with a local JSON report; it does not evaluate the test partition.
- `scripts/train_baseline.py`: fixed 60-epoch OpsSatNet-base run for the paper's five seeds, with live epoch progress, final-only test evaluation, checkpoints, and results.
- `tests/`: focused input-pipeline tests.
- `data/raw/`: local source files, excluded from Git.

## Run the first stage

Requires Python 3.11+ and NumPy. On Windows PowerShell:

```powershell
python -m pip install -e .
python scripts/download_data.py
python scripts/check_dataset.py
python -m unittest discover -s tests -v
```

To run the model structural tests, install the `train` extra on a compatible Python environment (`python -m pip install -e ".[train]"`). PyTorch 2.5.1 is pinned to match the paper's stated version; install a matching GPU build using the PyTorch instructions on the training computer if needed. The local data tests run without PyTorch; model tests are skipped when it is absent.

On the training computer, run the model checks and short data-to-optimizer smoke check before the complete experiment:

```powershell
python -m pip install -e ".[train]"
python scripts/download_data.py
python -m unittest discover -s tests -v
python scripts/smoke_train.py
```

The smoke check verifies the source checksum and official split, preprocesses the 1,594 training segments, runs two AdamW steps, and writes `results/smoke_train.json`. It does not use test samples for optimization or report test metrics. A passing smoke check is an integration check, not a reproduction of the published F1.

## Audited baseline status

A supplied independent-review archive verified all five 60-epoch final checkpoints, 300 epoch logs, exact saved prediction reproduction, and recomputed metrics. Our mean F1 was **0.949464** (sample SD 0.009920), precision **0.952172**, recall **0.946903**, MCC **0.935828**, and ROC AUC **0.989717**. The paper reports F1 **0.960**, precision **0.978**, recall **0.943**, MCC **0.950**, and ROC AUC **0.989**. This establishes a complete independent run, not exact equivalence to the authors' unpublished implementation. The original run's terminal exit code was unavailable; artifact checks support completion. The next experiment must use a validation partition derived only from official training data, keeping the official test split out of model and threshold selection.

## Model development validation

The fixed training-only split contains **1,275 fit** and **319 validation** segments. The completed five-seed validation experiment averaged F1 0.9303. See [results](docs/validation_results.md). Run `python scripts/make_model_validation_split.py`, then `python -u scripts/train_model_validation.py --device cuda --threads 4` on a CUDA training computer. See `docs/model_validation_protocol.md` before comparing candidate alarm blocks. This experiment does not change the published-paper reproduction.

## Full baseline run

After the tests and smoke check pass, run this from the repository root in a PowerShell terminal:

```powershell
python -u scripts/train_baseline.py --csv '..\opssat_baseline\data\segments.csv' --device cpu --threads 4
```

The command prints one progress line per epoch for each of the five predeclared seeds. It trains on all 1,594 official training segments for 60 epochs per seed, then evaluates the 529 official test segments once per seed at threshold 0.5. It writes an ignored `results/opssatnet_base_<UTC time>/` directory containing the manifest, epoch logs, final checkpoints, test predictions, per-seed metrics, and summary. `--dry-run` does one training epoch for seed 42, evaluates no test data, and writes no checkpoint. The current implementation assumes cosine minimum learning rate zero and normalization epsilon `1e-8` because the paper does not specify those values.

The `segments.csv` download is about 19 MB. Its Zenodo v2 MD5 is `72f109630abb933a386106897a631188`. Expected segment counts are 1,273 normal/321 anomalous in training and 416 normal/113 anomalous in test. The CSV's `anomaly` field is the binary target; `label` is a text field. Do not resplit the official test set.

## Reproduction rules

Use the [OpsSatNet paper](https://www.mdpi.com/1424-8220/26/19/6126) and [OPSSAT-AD v2 dataset](https://zenodo.org/records/15108715). The paper does not link public model weights or code. Build and train OpsSatNet-base first, then evaluate the untouched official test set at the final epoch and threshold 0.5. Keep any assumptions visible. The normalization epsilon in `preprocess.py` is provisional because the published text does not state its numeric value; verify it with the authors' code if available.

The complete project plan is in `../SMACD_2027_Satellite_Chip_Full_Project_Plan.pdf` when this repository is kept inside the existing `smacd` folder.

The four recurring validation errors have been investigated. See [observations and plots](docs/error_investigation.md) and reproduce them with scripts/investigate_validation_errors.py.

[Controlled waveform probes](docs/feature_probe_report.md) identify sensitivity to the post-peak bump in recurring false alarm 1098.

[Fitting-only bump study](docs/fitting_bump_report.md) compares local shape, physical rise time and raw amplitude across photodiode channels.

[Generic auxiliary evidence detector](docs/auxiliary_evidence_report.md) uses waveform and timing features with fitting-only out-of-fold and channel-holdout checks.

[External validation data and usage restrictions](docs/external_validation.md) records download status, sources and the requirement for approval before training on external datasets.

[Extended-model independent review](docs/extended_model_validation_review.md) records the completed joint-model experiment and its measured benefits and limitations.

[Model versions](docs/model_versions.md) identifies the original implementation and the separate proposed model, training entry points, checkpoints and next controlled experiments.

[Agreed open-source implementation flow](docs/open_source_flow.md) governs future model, hardware and verification work, dependency licensing and reproducibility records.
