# Local feature sensitivity in recurring validation errors

The five stored final checkpoints were evaluated on artificial edits of the four recurring validation errors. Each edit replaces a raw interval with a straight line between its endpoints, either halfway or fully. The original preprocessing is then applied. Controls replace other nonoverlapping intervals of the same width. Cases and intervals were selected by inspection of the validation error plots, so these results explain behavior on the examined examples and have no independent accuracy interpretation.

## Strongest finding

For normal CADC0894 segment 1098, the mean original anomaly score was 0.99710 and all five models raised alarms. Replacing the falling-edge-plus-bump interval reduced the score to 0.000136 and cleared every alarm. All seven full-strength nonoverlapping controls preserved all five alarms.

A follow-up separated the abrupt drop and small bump. Half-strength replacement of the bump interval alone reduced the mean score to 0.03427, clearing all five alarms. Full replacement reduced it to 0.000158. This interval spans original samples 41 through 45, with zero-based indexing, leaving the endpoints fixed. The half-strength modification changed the normalized model input by RMSE 0.01084. Several full-strength controls changed the normalized input more and preserved all five alarms.

Replacing only the drop had a smaller effect. Half strength left all alarms active, mean score 0.97345. Full strength left three alarms active, mean score 0.62443. These probes support a specific conclusion that the small post-peak bump strongly drives this false alarm under the tested edits. They do not establish why the data annotators considered the original segment normal or whether ignoring such bumps would be safe on true anomalies.

## Other cases

| Segment | Original mean score | Full target replacement | Interpretation |
| --- | ---: | ---: | --- |
| CADC0873 / 453, anomaly | 0.02313 | 0.01403, 0/5 alarms | Removing the central plateau does not recover the missed anomaly. Controls also leave all five decisions normal. The reason for the missed event remains unresolved. |
| CADC0892 / 936, normal | 0.96390 | 0.82404, 5/5 alarms | Shoulder replacement reduces the mean score, but individual seeds respond in both directions. Other regions change decisions more. The shoulder alone is not a sufficient explanation. |
| CADC0894 / 1781, anomaly | 0.000157 | 0.000128, 0/5 alarms | Removing the rising-edge feature does not recover the anomaly. The examined controls leave all five decisions normal. The event remains unresolved. |

## Implication for development

The 1098 result justifies examining how the detector distinguishes harmless local bumps from genuine anomalous discontinuities. A blanket smoother could erase true anomalies. Before choosing an improvement, compare representative normal and anomalous fitting examples using their local bump, derivative and timing features. The two persistent misses also motivate the proposed duration and raw-statistics branch, but its benefit remains to be measured using fitting-only model selection and fresh held-out evaluation.

## Limits and reproduction

Linear replacement creates artificial waveforms and can move a sample outside the physical data distribution. Original segment labels cannot be assumed to describe the modified waveform. Controls match interval width, with changed-input RMSE reported, and do not guarantee matched perturbation energy. Re-normalization can alter all input positions even when a raw edit is local. The conclusion applies to model sensitivity under these interventions. It does not identify a physical satellite fault or establish a successful detector fix.

Run the following from the repository root with NumPy, PyTorch and Pillow installed.

```powershell
python scripts/probe_validation_features.py --csv PATH_TO_SEGMENTS_CSV --archive PATH_TO_VALIDATION_ZIP --output results/feature_probes
```

Detailed scores, logits, intervention bounds, input changes and plots are stored in docs/feature_probes. No weights were updated during this investigation.
