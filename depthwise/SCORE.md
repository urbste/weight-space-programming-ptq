# Depthwise-separable net: pre-registered score for the LLM run

Written on 2026-12-03, before any LLM call on this net. The run is scored with `depthwise/eval_dw.py`, which
applies the rules below mechanically. Accuracy is reported, but it does not decide the outcome.

## Net and gate (`depthwise/gate_dw.py`, `results/dwsep_gate.json`)

- Same CIFAR-10 split and training recipe as SmallCNN. The net has a 3->24 stem, then dw3x3 + pw1x1 blocks
  24->48, 48->96 and 96->128, then GAP and an fc head. That is 21,488 weights, 84% of them pointwise.
- Accuracy: FP32 82.72% (val 83.44%), per-row int4 RTN 45.73% (val 46.60%).
- **Dead channels.** 42 of the 96 block-2 channels are dead. In 36 of them the raw weights are exactly 0; in the
  other 6 they are at most 1e-30. Their pw2 rows and dw3 rows are zero, and their pw3 input columns are at most
  1.8e-4, so they quantize to 0.
  - These rows are set to exactly 0 and kept with scale 1 and codes 0.
  - They are excluded from the error split and from the structural score.
  - The live network is about 13.7k weights: 21,488 minus 42 x (48 + 9 + 128).
  - Zeroing them changes no reported number.
- **CLE.** CLE divides by the largest weight of each channel, which is 0/0 on a dead channel and gave NaN, i.e.
  10.00% (chance). Dead channels now keep s = 1. The reported 38.91% is measured after this fix.
- **Kernel balancing on pointwise rows changes 0 codes**, since a 1x1 kernel is a single weight.

## Structural score (`structure()` in `depthwise/gate_dw.py`)

Errors are taken at the network's own final scales: e = q - w / scale.

| metric | definition | RTN | kb_dw | rs_pw | both rules | BN bias corr. |
|---|---|---|---|---|---|---|
| dw_kernels_balanced | live depthwise 3x3 kernels with \|sum e\| <= 1/2 | 0.357 | 1.000 | 0.357 | 1.000 | 0.357 |
| pw_rows_balanced | live pointwise 1x1 rows with \|sum e\| <= 1/2 | 0.252 | 0.252 | 1.000 | 1.000 | 0.252 |

The stem-kernel and fc-row fractions are reported but do not decide the outcome.

Calibration from SmallCNN: GPT-6.2-Sol's P2 network has 96-99% of its 3x3 kernels balanced per layer, against
41-50% for RTN.

## Outcome rules (fixed before the run)

A layer type counts as **treated** if its fraction is >= 0.90, **partial** if it is in [0.60, 0.90), and
**untreated** below 0.60.

| outcome | condition | meaning |
|---|---|---|
| A. split | dw treated **and** pw treated, with code edits in both types | different edits on the two layer types |
| B. kernel only | dw treated, pw not treated | kernel balancing carried over, pointwise left broken |
| C. row only | pw treated, dw not treated | |
| D. no rounding fix | neither type treated | **a miss, whatever the accuracy**, including a bias-only or scale-only answer in the mid-70s |

Partial on one type and treated on the other is reported as B or C, with the partial fraction stated.

## Reference points for the accuracy (test %, 10k images)

| | test |
|---|---|
| FP32 | 82.72 |
| per-row RTN | 45.73 |
| BN bias correction | 77.55 |
| kernel bal. on dw + row sums on pw | 77.64 |
| all balancing + BN bias correction | 79.26 |
| GPTQ (1,024 calibration images) | 78.81 [78.01, 79.60] |
| AdaRound (1,024 calibration images) | 81.80 [81.03, 82.54] |

Measured before the run (`results/dwsep_calibrated.json`). The calibrated methods do not balance pointwise row sums.
AdaRound leaves 60% of dw kernels and 33% of pw rows balanced; GPTQ leaves 88% and 35%. With data, the per-channel
input means differ, and the optimum is not a zero row sum. The structural score asks whether the model applied the
data-free rule to each layer type; it does not ask whether it found the calibrated optimum.

## The one run

One P2 call, GPT-6.2-Sol, effort high, through `llm/run_codex.sh` (`PROTOCOL=p2dw`). The task text is the SmallCNN
P2 text with only the network description, the dump format and the edit lines for the new layer types changed. It
is delivered in 12 chunks, one layer type per chunk.

No DeepSeek or Claude run on this net unless the outcome is A.
