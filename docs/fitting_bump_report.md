# Bumps in normal and anomalous fitting segments

This study uses the 478 photodiode segments within the existing 1,275-segment fitting partition. There are 397 normal and 81 anomalous segments. Feature measurements and label associations use this partition exclusively. The script verifies dataset checksum and regenerates the same partition with seed 2027.

## Definition and counts

A post-peak rebound is the largest rise from a preceding minimum after the global maximum. Height is divided by the segment's full amplitude range. Rise time is the time from that minimum to the rebound maximum, not the full width of a bump. This broad definition can include later peaks, noise or endpoint effects. Labels apply to entire segments, and there are no local bump fault labels in this analysis.

For a descriptive count, the table calls rebounds of at least 2% of the segment's range noticeable. This illustrative cutoff was chosen for the feature study. It has not been selected as an operating alarm threshold.

| Channel | Normal segments | Anomalous segments | Normal with rebound >=2% | Anomalous with rebound >=2% |
| --- | ---: | ---: | ---: | ---: |
| CADC0884 | 98 | 0 | 5 | 0 |
| CADC0886 | 4 | 1 | 0 | 1 |
| CADC0888 | 112 | 38 | 10 | 28 |
| CADC0890 | 2 | 7 | 0 | 4 |
| CADC0892 | 105 | 22 | 27 | 19 |
| CADC0894 | 76 | 13 | 30 | 11 |

CADC0894, the channel of recurring false alarm 1098, has substantial overlap. Rebounds occur in 39.5% of normal segments and 84.6% of anomalous segments at this cutoff. The median rebound height is 1.29% of full range in normal segments and 4.92% in anomalous ones. This supports the hypothesis that a model can learn a generally predictive bump association and still incorrectly flag a normal case. It does not establish how much the neural network relies on this association across all segments.

## Other distinguishing information

We also measured rise time in seconds, rise fraction of the segment, largest downward sample step, downturn before the main peak, total duration and raw amplitude. Detailed quartiles, ranges and individual fitting-segment values are stored in fitting_bump_study.

On CADC0894, fitting-data AUC is 0.764 for relative rebound height, 0.695 for rise time, 0.675 for relative rise duration and 0.794 for pre-peak downturn. An AUC of 0.5 indicates chance ranking. These values describe exploratory label associations in fitting data. They are not held-out performance estimates, and feature combinations have not been evaluated. The very small CADC0886 and CADC0890 groups cannot support stable per-channel conclusions.

Raw amplitude has fitting AUC 0.301 on CADC0894 and 0.094 on CADC0892 when higher amplitude predicts anomaly. The direction is reversed, suggesting that lower amplitude is associated with anomaly labels in these fitting groups. The paper's segment normalization removes most amplitude information. This supplies an additional hypothesis for a metadata branch, subject to checking training-set artifacts and generalization to new examples.

## Decision

Presence or absence of a bump alone is insufficient for an alarm verifier. Bump size, shape before and after the main peak, raw amplitude and physical duration are candidate joint inputs. A rule that broadly ignores bumps risks suppressing true anomalies.

The next experiment should fit a small candidate verifier using internal splits or out-of-fold predictions from the 1,275 fitting segments. Checkpoints already fitted on all 1,275 segments cannot provide honest out-of-fold detector scores for those same segments. Estimate candidate accuracy on examples excluded from both detector and verifier fitting, retaining false positives and false negatives in the comparison. The 319-segment development validation set has already informed hypotheses, which must be disclosed when reporting results.

## Reproduction

```powershell
python scripts/study_fitting_bumps.py --csv PATH_TO_SEGMENTS_CSV --output results/fitting_bump_study
```

Requires NumPy and Pillow. The feature implementation was checked on a flat waveform, a monotonic decline and a known rebound example. No model weights or alarm rules were fitted in this descriptive study.

![Relative rebound versus physical duration, by channel](fitting_bump_study/fitting_bump_distributions.png)
