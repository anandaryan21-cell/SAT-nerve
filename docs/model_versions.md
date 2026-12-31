# Original and proposed model versions

## Original model

The baseline is src/sat_nerve/model.py, class OpsSatNet. Its source remains byte-identical to the reviewed baseline, SHA-256 d9d4230b81a9fcd566ea2a28ee9e996ba0f9c456613cf45a2847cd99b53fe03c. The base variant has 257,746 trainable parameters. Use scripts/train_model_validation.py for the 1,275/319 development split or scripts/train_baseline.py for the published 1,594/529 protocol.

The five original development checkpoints are preserved locally in checkpoints/original_validation_20261230T180811Z, including provenance and the original manifest. These binaries are excluded from Git.

## Proposed model

The candidate is src/sat_nerve/proposed_model.py, class ProposedOpsSatNet. It derives from the original architecture and joins 128 pooled signal features with 15 standardized evidence features. Its classifier has 143 inputs and 64 hidden values. There are 258,706 trainable parameters. Shared blocks use the original implementation, and proposal changes belong in the proposed files.

src/sat_nerve/proposed_data.py prepares fitting-only evidence scaling and restores its saved conventions. scripts/train_proposed_validation.py provides the separate training entry point. This source was integrated from the reviewed remote experiment, with descriptive module and class names. The training manifest now records the actual current Git commit when available, replacing the remote experiment's fixed starting-commit literal.

The five proposed checkpoints are preserved locally in checkpoints/proposed_validation_20261231T172831Z with the required scaler, manifest and provenance. Existing remote checkpoints load strictly with the renamed class. Both model versions passed checkpoint restoration checks, and all fifteen tests passed.

To reproduce a proposed run, create the development split first, then use an available CPU or CUDA device.

```powershell
python scripts/make_model_validation_split.py --csv PATH_TO_SEGMENTS_CSV
python -u scripts/train_proposed_validation.py --csv PATH_TO_SEGMENTS_CSV --split results/model_validation_split_2027.json --device cuda --threads 4
```

The script creates a new result directory for each full run. There is no need to repeat training merely because the implementation has been integrated under its proposed-model filenames.

## Next research decision

Retain this candidate while testing which evidence group produces its benefit. Mean development F1 increased from 0.93030 to 0.94611, but two seeds declined and all four persistent errors remained. This supports a controlled ablation before a broad architecture search.

Compare full evidence, local shape features only, raw magnitude/timing features only, and zero evidence. Each condition must be trained with its feature mask, identical folds and budgets, fitting-only scalers and repeated seeds. Keeping the 143-input head in these conditions provides a control for the added classifier capacity. A mask applied only at inference measures sensitivity and does not replace retrained ablation.

Select evidence groups using internal fitting folds. Report paired changes in false alarms, misses and F1, including new errors. The previously inspected 319 examples have informed hypotheses, so development gains are exploratory. Use independent evaluation before claiming generalization.

Before external scoring, define sensor-type mapping, measurement units, time conventions and missing metadata handling. SMAP lacks physical timestamps and calibrated raw amplitudes. Choose compatible features or a documented missing-metadata strategy through OPS-SAT fitting experiments. Obtain explicit user approval before any training, calibration fitting or other fitted adaptation using ESA-ADB or SMAP.

If controlled ablations fail to produce consistent gains, the next alternatives are a learned local-feature branch or time-aware/multiscale signal representations. Evaluate one change at a time and retain the original baseline for every comparison. Additional architecture complexity should follow a demonstrated limitation rather than the desire to correct four particular examples.
