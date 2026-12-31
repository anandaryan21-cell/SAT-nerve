# Independent extended-model validation review

The user referenced the original validation archive. That archive has the same SHA-256 as the previously reviewed baseline. The extended-model ZIP was also found in Downloads and was reviewed for the requested change-impact comparison.

Extended archive SHA-256 is ec34f01ec9d2cb0367f6975f31cb174df1ead221bb4336539940ffc51f753e60. The run uses the 1,275 fitting and 319 validation segments of split seed 2027, with 60 epochs for seeds 42, 1, 7, 123 and 2024. The model joins 128 pooled CNN features with 15 fit-standardized evidence features and uses one jointly trained classification head.

## Verification

Checked ZIP CRCs and listed file hashes, matching original modules, regenerated split membership, exact fitting-only scaler reconstruction, all 300 epoch records with 1,275 samples and 20 batches each, strict checkpoint loads, finite state tensors, and BatchNorm counters of 1,200 per checkpoint. CPU checkpoint replay matched every one of the 1,595 saved alarm decisions. Maximum absolute CPU/GPU probability difference was 0.002101. Recomputed validation metrics agreed with saved overall reports. Inspection of the training source confirmed fitting-only optimizer inputs, fresh initialization and final-epoch validation scoring.

## Matched results

| Metric | Original | Extended |
| --- | ---: | ---: |
| Mean precision | 0.93508 | 0.94785 |
| Mean recall | 0.92615 | 0.94462 |
| Mean F1 | 0.93030 | 0.94611 |
| Sample SD of F1 across seeds | 0.01877 | 0.00487 |
| Mean false alarms per 254 normal segments | 4.2 | 3.4 |
| Mean misses per 65 anomalous segments | 4.8 | 3.6 |
| Trainable parameters | 257,746 | 258,706 |

Mean F1 improves by 1.58 percentage points. False alarms fall by 19.0% and missed anomalies by 25.0% on average. Parameter count increases by 960, approximately 0.37%. Feature extraction, storage, scaling, latency, energy and physical area costs remain unmeasured.

| Seed | Original FP / FN | Extended FP / FN | F1 change |
| --- | --- | --- | ---: |
| 42 | 5 / 5 | 5 / 3 | +0.01632 |
| 1 | 4 / 3 | 3 / 4 | -0.00083 |
| 7 | 3 / 3 | 4 / 3 | -0.00728 |
| 123 | 6 / 5 | 3 / 4 | +0.02971 |
| 2024 | 3 / 8 | 2 / 4 | +0.04112 |

The extended model corrects 14 original error occurrences and introduces 4 error occurrences across the five seed/sample comparisons. These correspond to 10 unique corrected examples and 4 unique examples with newly introduced errors. Five seeds evaluate the same 319 examples, so 1,595 comparisons are not independent evaluation examples.

## Four persistent errors

CADC0873/453 and CADC0894/1781 remain missed anomalies in all five runs. CADC0892/936 and CADC0894/1098 remain false alarms in all five runs. Thus the improvement appears on other validation examples. The waveform probe's bump sensitivity remains relevant, but this joint evidence branch has not corrected that false alarm.

## Verdict and interpretation

The extended experiment is complete and internally consistent. It improves average development-validation performance with little added parameter storage, while two seeds have lower F1 and the four motivating examples remain unresolved. The architecture and evidence features were informed by this development validation set. These results support further investigation, but do not establish independent cross-mission performance, a physical fault explanation, or a validated hardware advantage. No external-dataset training is authorized.

Before model selection, examine the new errors and compare evidence contributions through controlled ablations using fitting-only selection. Reserve a frozen model and predefined input conventions for external validation. SMAP lacks physical timestamps and calibrated raw amplitudes, so metadata compatibility must be addressed before interpreting external scores.
