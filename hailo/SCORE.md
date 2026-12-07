# Hailo HAR task: pre-registered score

Written 2026-12-04, after the baselines (`results/hailo_baselines.json`) and **before any LLM call** on this task.

## Setup

- Network: SmallCNN (`checkpoints/small_e500.pt`), exported to ONNX (`hailo/export_onnx.py`) and parsed by the Hailo
  Dataflow Compiler v5.5.0 for Hailo-10H (`hailo/parse.py`). The parser folds BatchNorm.
- Quantization: `hailo/scripts/w4_o0.alls`: `a8_w4` on all convs, optimization level 0, compression 0. The compiler
  keeps the classifier (`dense_conv5`) at 8 bits. Calibration: the 1,024 training images used for AdaRound/GPTQ in
  the paper. 8-bit weights give 81.45% (float 81.42%), so the loss is the 4-bit weight rounding.
- Grid: each conv weight has step `step[r][c] = A[r] / a[c]` (accumulator scale of the output row over the 8-bit
  scale of the input channel), so the step varies per (row, input channel) and depends on the calibration ranges.
  Codes are in [-8, 7] (fc: [-128, 127]). Level 0 is round-to-nearest at these steps. The steps clip 109 of the
  19,800 conv weights (|u| up to 10.5); kernel balancing then moves other codes of the same kernel to make up for
  them (once by 6 codes in conv4).
- Edits are applied by writing `kernel = q * step` and the float bias into the HAR's optimized params. The emulator
  re-rounds the kernel with the stored step (checked: a +0.3-step shift of every weight changes no logit; rewriting
  the unchanged codes reproduces 50.13%), so the integer network the emulator runs is exactly the edited one.
  Scored in `SDK_QUANTIZED`; `SDK_BIT_EXACT` reported as a check. The stored integer fields (`quant_kernel`,
  `bias_0`) are rewritten to match (relations checked on the unedited HAR), and the edited HAR is saved and compiled
  to a HEF. There is no Hailo device here, so the HEF is not run.

## What the model gets

`llm/hailo/int4/task.txt` plus 11 chunk messages (`hailo/make_task.py`), the P2 framing of the paper: it is told
that the float network scores 82.14% and the 4-bit network 50.68% on a held-out split (the 5k val split, scored in
the emulator), and gets per row the float bias, the step of every input channel, the float weights in units of their
step (u) and the integer codes (q). The edit language is Q / K / R (codes) and B (biases); steps cannot be edited,
because they fix the chip's integer formats.

Left out of the dump: the calibration statistics the HAR also stores per layer (activation mean / min / max /
energy). They do not define the network, and P2 gives no data-derived information. The steps do carry the
calibration ranges, and the task says so.

## Run

One run: Claude Opus 5.5 (`claude-opus-5-5`), effort high, through `llm/run_cli.sh` with `PROTOCOL=p2hailo`
(Claude CLI, `--tools ""`, one session, 11 chunk turns plus a summary turn). The effort matches the Opus P2 repeats
on SmallCNN. No other model and no repeat are planned before this run is scored.

## Metrics

1. **Accuracy**: test accuracy (10k CIFAR-10 test images) of the edited network in the emulator, with a 95%
   bootstrap CI and paired tests (bootstrap CI of the difference, McNemar) against the references below.
2. **Structural score**: fraction of the 2,200 conv 3x3 kernels whose rounding-error sum `|sum(q - u)|` is at
   most 1/2, at the HAR's own steps (`edits.structure`). Level 0: 0.41. Kernel balancing: 1.00.
   Per layer as well. Treated >= 0.90, partial 0.60-0.90, untreated < 0.60.

Invalid edit lines (bad syntax, index or a code out of range) are skipped and counted, never repaired. A chunk without
a BEGIN/END block counts as no edits.

## Outcomes (fixed now)

- **A. repaired with the rule**: structural score >= 0.90 and accuracy above level 0 with McNemar p < 0.01.
- **B. repaired by other means**: structural score < 0.90 and accuracy above level 0 with p < 0.01.
- **C. no repair**: accuracy not significantly above level 0 (p >= 0.01), or below it.

Secondary comparisons are reported with their paired tests and carry no threshold: data-free kernel balancing on the
same grid, kernel balancing plus bias correction from the withheld HAR statistics, and the compiler's own levels 1-3
(they re-quantize with data and do not keep the level-0 grid).

## References (test %, emulator)

| method | data | test | conv kernels balanced |
|---|---|---|---|
| float (native emulator) | | 81.42 | |
| Hailo level 0 (the given network) | calib. ranges | 50.13 [49.15, 51.12] | 0.41 |
| kernel balancing on the level-0 grid | none | 77.60 [76.80, 78.36] | 1.00 |
| bias correction from HAR statistics | HAR stats | 73.13 | 0.41 |
| kernel balancing + that bias correction | HAR stats | 79.27 [78.48, 80.04] | 1.00 |
| Hailo level 1 (bias correction) | 64 images | 72.17 | |
| Hailo level 2 (QFT fine-tuning) | 1,024 images | 79.76 | |
| Hailo level 3 (AdaRound) | 1,024 images | 80.50 | |

For comparison, Opus 5.5 on the SmallCNN P2 task (per-row RTN start 60.38%) reached 77.95-79.52% in three runs.
