# Investigation of recurring validation errors

Checked 31 December 2026 using the verified validation archive, official dataset MD5 72f109630abb933a386106897a631188, split seed 2027 and five final checkpoints. The 319 validation segments supplied the errors. The 1,275 fit segments supplied comparison examples.

## Findings

All four errors are confident across seeds. A shared threshold would have to exceed 0.999847 to remove every recurring false alarm and be at or below 0.000006853 to detect every recurring missed anomaly. Those requirements conflict. The original signal sampling is regular in all four examples, with positive timestamp gaps throughout. Thus irregular timestamp gaps do not explain these particular mistakes.

| Channel / segment | Dataset label | Anomaly score range | Observed evidence |
| --- | --- | --- | --- |
| CADC0873 / 453 | Anomaly | 0.000159–0.074678 | A long, smooth asymmetric magnetometer profile. Its 526 samples exceed every normal fitting example on this channel. Four of the five closest normalized fitting shapes are normal. Duration information is removed by the input transformation. |
| CADC0892 / 936 | Normal | 0.902707–0.993588 | A shoulder followed by a larger illumination peak. Its closest normalized normal neighbor is 231, but anomaly 945 also has a shoulder and is nearby. The models correctly classify both fitting neighbors with strong scores. |
| CADC0894 / 1098 | Normal | 0.994538–0.999847 | A rapid falling edge and a small bump follow the main peak. Anomaly 1776 has a similar falling-edge pattern. Several normal fitting examples are also close in overall normalized shape. |
| CADC0894 / 1781 | Anomaly | 0.00000685–0.000293 | A largely smooth illumination peak with a small feature on its rising edge. Its four closest normalized fitting neighbors are normal. Normal 1157 has similar overall shape but 41 samples versus 458, and maximum 0.841 versus 0.379. |

## What the evidence supports

The models appear sensitive to local shape features such as shoulders, abrupt falls and small bumps. The normal 1098 resembles the anomalous fitting example 1776 in the region after the main peak. Conversely, anomalous 1781 resembles smooth normal examples. All five checkpoints classify the selected normal and anomalous fitting neighbors correctly. This suggests a learned distinction that fails to generalize on these examples, with overlapping normal and anomalous shapes. It does not establish which individual feature causes a prediction.

Original duration and scale distinguish some pairs that become close after normalization. This supports testing a small metadata or raw-statistics branch. However the raw statistics of both false alarms fall within the observed normal fitting ranges, so a simple range alarm has no demonstrated solution here. Channel CADC0894 has only 13 anomalous fitting examples versus 76 normal ones, limiting coverage of anomaly diversity. CADC0873 has 59 anomalous fitting examples versus 293 normal ones.

The timestamps show uniform 1-second sampling for 453, 936 and 1781, and uniform 5-second sampling for 1098. None has repeated or reversed timestamps. These checks address these four segments only.

## Limits and next experiments

The dataset provides binary segment labels. Label correctness, precise abnormal intervals and physical failure causes require expert context. Similar signals with opposite labels do not by themselves demonstrate annotation mistakes. Nearest neighbors here use sample-aligned normalized RMSE within the same channel, which may miss shifted or local features. Each plot scales its vertical axes independently and prints the plotted range.

Next, use controlled, physically interpretable perturbations of the suspected local regions and compare score changes across all checkpoints. Treat those checks as model-behavior probes, not accuracy measurements. Then compare shape-only inputs with duration, scale and local-shape features using fitting-only model selection or out-of-fold predictions. Reserve fresh held-out examples for evaluating any rule derived from this investigation. The four examined examples already influenced hypothesis development.

## Reproduction

Run from the repository root with the original CSV and shared validation ZIP paths.

```powershell
python scripts/investigate_validation_errors.py --csv PATH_TO_SEGMENTS_CSV --archive PATH_TO_VALIDATION_ZIP --output results/error_investigation
```

Requires NumPy, PyTorch and Pillow. The script checks the dataset checksum and split membership, reads the saved validation scores, finds same-channel neighbors, and replays neighbor predictions on CPU. Detailed observations and plots are stored under docs/error_investigation in the committed report. Reproduction on another platform can have small floating-point differences.
