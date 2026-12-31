# Reserved external validation datasets

User instruction recorded 31 December 2026. ESA-ADB and NASA SMAP are reserved for external validation. Obtain explicit user approval before training, fine-tuning, fitting calibration or normalization statistics, or selecting hyperparameters using either dataset. The source split names train and test do not change this restriction.

Local storage is outside the Git repository at ../external_validation. Data acquisition performs integrity and format checks only. Freeze the model and define windowing, sensor-type handling, missing metadata and scoring conventions before the external experiment.

## ESA Anomaly Dataset

Pinned release 15237121 contains ESA-Mission1.zip, ESA-Mission2.zip and ESA-Mission3.zip, totaling 11,609,189,449 bytes. Keep the source archives and publisher metadata. Completion requires published MD5 checks and ZIP CRC verification. Partial .part or .ranges files are pending transfers and cannot be treated as complete datasets.

Dataset source https://zenodo.org/records/15237121

## NASA SMAP / Telemanom

The documented S3 archive returned HTTP 403 and the documented Kaggle API endpoint returned HTTP 404 during acquisition. Original-format arrays have been acquired from the public appleparan/telemanom mirror pinned to revision 2d22e1061be83a88b7b9e48df35163d5147adc9d. Verify each array against the mirror's LFS SHA-256 and size, load with allow_pickle=False, and check label bounds. This verifies the mirror's contents, not byte equivalence to the unavailable original archive.

The original label CSV matches the mirror's Git blob. It contains 55 SMAP label rows for 54 unique channel IDs because P-2 appears twice with different anomaly intervals. Preserve both rows and resolve the scoring convention before evaluating P-2. Acquire the 108 original-format arrays corresponding to those unique channels, retaining source train/test folders while reserving both for validation only.

Upstream data is anonymized in time and scaled using test-set minima/maxima. Physical elapsed time and calibrated raw amplitude cannot be recovered from these arrays. The extended model's duration and amplitude evidence will therefore need a documented external-input convention. Do not invent physical timestamps or fit an adapter using external labels.

Original source https://github.com/khundman/telemanom

Pinned mirror https://huggingface.co/datasets/appleparan/telemanom/tree/2d22e1061be83a88b7b9e48df35163d5147adc9d

Completion and file hashes are recorded in DOWNLOAD_MANIFEST.json under each dataset's local directory. Check those manifests before calling a dataset available for evaluation.

## Acquisition status

NASA SMAP is complete and verified, 108 arrays totaling 114,779,824 bytes. The tracked smap_download_manifest.json records each source URL and SHA-256. ESA acquisition is in progress because of slow and interrupted server transfers. Its resumable controller writes DOWNLOAD_PROGRESS.json locally, then writes DOWNLOAD_MANIFEST.json only after all archive checks pass.
