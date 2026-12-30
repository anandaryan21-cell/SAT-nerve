# OpsSatNet architecture reproduction notes

Primary source: [Peng et al., *OpsSatNet*, Sensors 26(19), 6126 (2026)](https://www.mdpi.com/1424-8220/26/19/6126), sections 3.2-3.6 and Table 2. This is an independent implementation; the paper does not link a source repository or model checkpoint.

## Directly specified in the paper

- Input is one resampled, standardized telemetry segment of 256 positions and one sensor-type ID (magnetometer or photodiode). Individual channel ID is not a model input.
- Base block widths: 16, 32, 64, 128; tiny widths: 8, 16, 32. Each residual block has two kernel-7 same-padded convolutions with dilation 1, 2, 4, or 8 by depth, each followed by batch normalization. ReLU follows the first BN; FiLM is applied after the second BN and before adding the 1x1 residual shortcut; final ReLU follows addition.
- FiLM uses a learned type embedding of scale and shift per output channel, initialized to zero so the initial scale is one. Additive attention uses tanh, a softmax over time, and weighted temporal pooling. A two-layer MLP with dropout produces one logit, followed by sigmoid for probability.

## Explicit implementation assumptions to verify

- The paper states the attention hidden width is half the final backbone width. It does **not** state the classifier hidden width; we use half the final width (64 base, 16 tiny). With ordinary biases in all convolutions and linears and affine BatchNorm, this gives the published parameter totals exactly.
- We use `Linear -> ReLU -> Dropout(0.2) -> Linear` for the classifier. The paper does not give the activation/dropout order, so matching the count does not validate this order.
- We use default PyTorch BatchNorm1d settings unless author code shows otherwise. Running means/variances are buffers, not trainable parameters.
- `preprocess.py` currently uses `epsilon=1e-8` because the published normalization equation does not give a numerical epsilon. This must be checked before claiming exact reproduction.
- `scripts/train_baseline.py` uses PyTorch `CosineAnnealingLR(T_max=60, eta_min=0.0)` stepped after each epoch. The paper names a cosine schedule but does not state its minimum rate or step granularity; this is an explicit reproduction assumption.
- `forward` returns logits for `BCEWithLogitsLoss`; `predict_proba` applies sigmoid. This is mathematically the paper's binary probability model, subject to numeric details.

## Parameter accounting

The four base blocks contribute 2,096 + 11,616 + 45,760 + 181,632 = **241,104** trainable parameters. Attention contributes **8,321** (128-to-64 and 64-to-1 1x1 convolutions). The 128-to-64-to-1 classifier contributes **8,321**. Sum: **257,746**, the published base count. The same formula gives **16,298** for tiny. The PyTorch structural tests check these totals when PyTorch is available.

Matching parameter counts is a necessary architecture sanity check, not evidence that trained predictions or published F1 have been reproduced. The next gates are a forward-pass test, a short training smoke run, then the predeclared five-seed 60-epoch experiment on the official split.
