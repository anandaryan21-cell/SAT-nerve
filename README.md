# SAT-nerve

Open-source reproduction of OpsSatNet-base on OPSSAT-AD, followed by a hardware implementation and protection study for the SMACD 2027 Open-Source Design Challenge. **Current stage: verified data loading and first model implementation; no model has been trained.**

## Repository map

- `src/sat_nerve/dataset.py`: segment loader, 0/1 target, official split and sensor-type mapping.
- `src/sat_nerve/preprocess.py`: sample-index interpolation to 256 positions and instance normalization.
- `src/sat_nerve/model.py`: independent PyTorch implementation of OpsSatNet-base and tiny.
- `docs/model_assumptions.md`: paper details, parameter accounting, and explicit assumptions.
- `scripts/download_data.py`: public Zenodo v2 download with checksum verification.
- `scripts/check_dataset.py`: check the split against the paper.
- `scripts/smoke_train.py`: two real-data optimizer steps on the official training partition, with a local JSON report; it does not evaluate the test partition.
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

The `segments.csv` download is about 19 MB. Its Zenodo v2 MD5 is `72f109630abb933a386106897a631188`. Expected segment counts are 1,273 normal/321 anomalous in training and 416 normal/113 anomalous in test. The CSV's `anomaly` field is the binary target; `label` is a text field. Do not resplit the official test set.

## Reproduction rules

Use the [OpsSatNet paper](https://www.mdpi.com/1424-8220/26/19/6126) and [OPSSAT-AD v2 dataset](https://zenodo.org/records/15108715). The paper does not link public model weights or code. Build and train OpsSatNet-base first, then evaluate the untouched official test set at the final epoch and threshold 0.5. Keep any assumptions visible. The normalization epsilon in `preprocess.py` is provisional because the published text does not state its numeric value; verify it with the authors' code if available.

The complete project plan is in `../SMACD_2027_Satellite_Chip_Full_Project_Plan.pdf` when this repository is kept inside the existing `smacd` folder.
