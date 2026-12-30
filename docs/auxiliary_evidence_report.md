# Generic auxiliary evidence detector

## Design and evaluation

The candidate accepts one waveform and timestamps in seconds. It extracts 15 general properties, including shape variation, peak position, relative rises and falls, raw amplitude statistics, physical duration and timestamp spacing. Channel IDs, segment IDs, absolute sample positions and labels are excluded from its input features. No feature is restricted to the location of any of the four inspected errors.

A 16-parameter linear logistic classifier combines those features. It is a low-complexity experimental candidate for additional detection evidence. General feature construction does not guarantee generalization. Cross-channel and cross-mission evidence is required before claiming broad applicability.

Features were motivated by the previous exploratory error analysis. I chose L2 regularization 0.01, a fixed decision threshold of 0.5, and LBFGS with at most 100 iterations as initial experimental settings. No hyperparameter search was run. Scaling statistics and class weights are fitted exclusively to each training fold. Parameters and scaling statistics for every fold are saved with the results.

## Internal results

Both protocols use only the 1,275 fitting segments, comprising 1,019 normal and 256 anomalous segments. Each prediction comes from a classifier that excluded that example during fitting. The 319 development validation examples and the 529 official test examples supply no features or predictions for this experiment.

| Evaluation | Detected anomalies | Misses | False alarms | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Channel/label-stratified five-fold | 226 | 30 | 30 | 0.8828 | 0.8828 | 0.8828 |
| Leave one entire channel out | 223 | 33 | 44 | 0.8352 | 0.8711 | 0.8528 |

The five-fold protocol uses deterministic SHA-256 ordering with seed 2028 within channel/label groups. Some sparse groups cannot supply both classes to every evaluation fold. Each fitting fold contains both classes. The channel-holdout protocol excludes every segment of the evaluated channel from classifier fitting and scaling, then pools the nine held-out prediction groups.

The lower result on held-out channels shows residual dependence on channel distributions. All channels still come from the same mission, and segment partitions do not establish temporal independence. These results are exploratory internal checks. They cannot be compared directly with the CNN's 319-segment development score, which uses different evaluation examples and training budgets.

## What is established and what remains

The generic features contain anomaly-related information across the fitting examples, including some transfer to excluded channels. Whether the auxiliary classifier corrects errors the CNN makes requires matched held-out predictions from both models. CNN checkpoints trained on all 1,275 fitting examples cannot be used to measure combined performance on those same examples.

The next combined experiment needs inner folds in which the CNN and auxiliary model are both fitted without the evaluated examples. Any learned alarm confirmation or additional detection rule must also exclude its final evaluation examples from fitting. Both false alarms and missed anomalies must be measured jointly. A confirmation-only policy can suppress genuine anomalies, while an additional alarm policy can raise extra false alarms.

External mission experiments must define sensor units, timestamp conventions, window boundaries and label conversion in advance. Model and policy selection should finish before the corresponding final held-out evaluation. These requirements apply to the research claim, rather than imposing a particular number of hardware blocks.

## Reproduction

```powershell
python scripts/evaluate_auxiliary_evidence.py --csv PATH_TO_SEGMENTS_CSV --output results/auxiliary_evidence
python -m unittest discover -s tests -v
```

Requires the existing train environment. All ten tests passed, including feature checks for constant and short signals, invalid timestamps and values, and shape-ratio invariance under positive scale and offset changes. The internal experiment reproduced the same metrics on two runs. Saved outputs in auxiliary_evidence include all held-out predictions, fold parameters, feature names and package versions. No combined detector performance or hardware implementation is established by this experiment.
