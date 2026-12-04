"""P2-style task for the Hailo-quantized SmallCNN: the int4 network inside the HAR (Hailo DFC v5.5.0, Hailo-10H,
a8_w4, optimization level 0), rendered as text. Same framing and chunking as the SmallCNN P2 task
(llm/layerwise/int4/), with the format, the starting point and the edit language of the HAR.

What the dump contains, per layer: the graph (from the HN), the float kernel (BatchNorm folded by the parser) in units
of each weight's step, the integer codes, the steps and the float biases. Left out: the per-layer calibration
statistics the HAR also stores (activation mean / min / max / energy), which do not define the network and would hand
the model data-derived information that P2 does not give. The steps themselves depend on the calibration (see the
task text); that is stated.

WSL:  python hailo/make_task.py   -> llm/hailo/int4/{task.txt, chunk01.txt ... chunk11.txt}, hailo/work/task_meta.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from har_lib import LAYERS, ROOT, Har, data, k  # noqa: E402
from hailo_sdk_client import InferenceContext  # noqa: E402

OUT = Path(ROOT) / "llm/hailo/int4"
CHUNKS = [("conv1", 0, 8), ("conv2", 0, 16), ("conv3", 0, 16), ("conv3", 16, 32)] + \
         [("conv4", a, a + 8) for a in range(0, 48, 8)] + [("dense_conv5", 0, 10)]
IC_PER_LINE, PER_LINE = 8, 16
NAME = {"conv1": "conv1", "conv2": "conv2", "conv3": "conv3", "conv4": "conv4", "dense_conv5": "fc"}


def f2(v):
    s = f"{v:.2f}"
    return "0.00" if s == "-0.00" else s


def dump(h, layer, r0, r1):
    n = NAME[layer]
    u, q, st = h.u(layer), h.codes(layer), h.step(layer)
    b = h.p0[k(layer, "bias")]
    lines = [f"## {n} rows {r0}-{r1 - 1}"]
    for r in range(r0, r1):
        lines.append(f"{n} r{r} bias {float(b[r]):.4f}")
        if u.ndim == 4:
            nin = u.shape[2]
            ker = lambda a, c: a[:, :, c, r].reshape(-1)  # noqa: E731  (kh, kw) row-major -> pos 0..8
            for c0 in range(0, nin, IC_PER_LINE):
                cs = range(c0, min(nin, c0 + IC_PER_LINE))
                lines.append(f"{n} r{r} step " + " | ".join(f"c{c}: {float(st[0, 0, c, r]):.5g}" for c in cs))
            for tag, arr, f in (("u", u, f2), ("q", q, str)):
                for c0 in range(0, nin, IC_PER_LINE):
                    grp = [f"c{c}: " + " ".join(f(x) for x in ker(arr, c)) for c in range(c0, min(nin, c0 + IC_PER_LINE))]
                    lines.append(f"{n} r{r} {tag}  " + " | ".join(grp))
        else:
            for tag, vals, f in (("step", st[:, r], lambda v: f"{float(v):.5g}"), ("u", u[:, r], lambda v: f2(float(v))),
                                ("q", q[:, r], lambda v: str(int(v)))):
                for i0 in range(0, len(vals), PER_LINE):
                    lines.append(f"{n} r{r} {tag}{'  ' if tag != 'step' else ' '}i{i0}: "
                                 + " ".join(f(x) for x in vals[i0:i0 + PER_LINE]))
    return lines


TASK = """\
You are given a small convolutional network for CIFAR-10 (10 classes: airplane, automobile, bird, cat, deer, dog,
frog, horse, ship, truck) as it sits inside a Hailo archive (HAR) after the Hailo Dataflow Compiler quantized it
for the Hailo-10H neural accelerator: 4-bit weights, 8-bit activations. The archive keeps the float32 weights next
to the integer ones. Your task: edit the 4-bit network so that it classifies as accurately as possible.

RULES
- No tools: no code execution, no calculator, no files, no internet. Do every computation in your own
  reasoning and write the numbers directly.
- You cannot run the network. There is no data and there are no activation statistics: what is below is all
  you get.
- You may only change integer weight codes and biases. The result must remain valid for the chip: conv codes are
  4-bit integers in [-8, 7], fc codes 8-bit integers in [-128, 127], one float bias per output row. The steps
  (scales) are fixed: they set the integer format of every activation and accumulator on the chip and cannot be
  edited. The architecture stays as it is.

NETWORK (from the archive's graph)
Input: 3x32x32 RGB image, normalized per channel with mean (0.4914, 0.4822, 0.4465), std (0.2470, 0.2435, 0.2616).
  conv1: Conv2d 3->8,   3x3, padding 1 (SAME), bias, then ReLU
  conv2: Conv2d 8->16,  3x3, padding 1, bias, then ReLU, then MaxPool 2x2
  conv3: Conv2d 16->32, 3x3, padding 1, bias, then ReLU, then MaxPool 2x2
  conv4: Conv2d 32->48, 3x3, padding 1, bias, then ReLU, then global average pooling
  fc:    dense 48->10 (logits; prediction = argmax)
The network was trained with BatchNorm after every conv; the compiler folded BatchNorm into the conv weights and
biases, so the network above is complete as written.

4-BIT FORMAT AND STARTING POINT
The chip multiplies 8-bit activation codes by integer weight codes and sums the products in an integer
accumulator, one per output channel. Each activation channel c has its own 8-bit scale a[c], and each output row r
has one accumulator scale A[r], so the weight connecting input channel c to output row r has the step
  step[r][c] = A[r] / a[c]
and its effective value is w = q * step[r][c], with q the integer code. All nine weights of one 3x3 kernel (one row,
one input channel) share one step; different input channels of the same row have different steps. The activation
scales a[c] were set by the compiler from the value ranges it saw on 1,024 calibration images; you get only the
resulting steps.
The given network is the compiler's quantization at optimization level 0: every weight rounded to the nearest
code at these steps, q = round(w_float / step) clipped to the code range, biases kept in float (the chip
stores them at the much finer accumulator step). With 8-bit instead of 4-bit weights the same
compiler gives the float accuracy, so the loss below is the 4-bit weight rounding.
On a held-out split the float32 network scores {fp_val:.2f}% and this 4-bit network, run in the compiler's emulator
of the chip, scores {q_val:.2f}%.

DUMP FORMAT (in the chunk files)
For every layer and output row r:
  "<layer> r<r> bias <b>"                       the float bias of the row
  "<layer> r<r> step ...", one or more lines    the step of each input channel ("c<i>: <step>")
  "<layer> r<r> u ...", one or more lines       FLOAT32 weights in units of their step: w_float = u * step
  "<layer> r<r> q ...", one or more lines       the INTEGER codes of the given network (q = round(u))
conv layers: values are grouped per input channel; each group is "c<i>:" followed by the 3x3 kernel in
row-major order (position p = 3*kh + kw, 0..8). Long rows are split over several lines (c0-c7, c8-c15, ...).
fc: one step, u and q per input feature 0..47, in order, split over lines of 16 ("i0:" marks the first index on the
line).

EDIT LANGUAGE (your answer)
  Q <layer> <row> <in_ch> <pos> <code>     set one conv code (pos 0..8), code in [-8, 7]
  Q fc <row> <in> <code>                   set one fc code, code in [-128, 127]
  K <layer> <row> <in_ch> <9 codes>        replace a whole 3x3 kernel (conv only)
  R fc <row> <48 codes>                    replace a whole fc row
  B <layer> <row> <bias>                   set a row's bias (float)
Rows/channels/positions are 0-based. Anything you do not edit stays as in the given network. If a parameter
is edited twice, the later line wins. There is no fixed limit on the number of edits, but your whole answer
is spread over one response per chunk (see below).

ANSWER FORMAT
Per chunk, as described under DELIVERY IN CHUNKS.

DELIVERY IN CHUNKS (this experiment)
The dump is NOT in this file. It is delivered in {n} chunk files, read one after another:
{listing}
Work strictly chunk by chunk. In EACH response:
  1. read exactly one chunk file (the next one in order),
  2. think about that chunk only (you may use everything you have seen so far),
  3. write the edit lines for the rows of that chunk as plain text, between a line "BEGIN CHUNK <k>" and a
     line "END CHUNK <k>" (write "BEGIN CHUNK <k>" / "END CHUNK <k>" with nothing between if you make no edits),
  4. in the same response, read the next chunk file.
Because every chunk gets its own response, you have the budget to treat EVERY row of every layer; you do not need
to restrict yourself to a few rows or layers. After the last chunk, send a final message with a short summary
(what you changed and why) and "TOOLS USED: <every tool call>". Do not repeat the edit lines in the final message.
"""


def main():
    h = Har()
    xv, yv = data("val")
    fp_val = h.accuracy(h.p0, xv, yv, InferenceContext.SDK_NATIVE)[0]
    q_val = h.accuracy(h.p0, xv, yv)[0]
    meta = {"fp_val": fp_val, "q_val": q_val, "code_ranges": {}, "rtn_hits_min": {}}
    for L in LAYERS:
        q = h.codes(L)
        meta["code_ranges"][L] = h.qrange(L)
        meta["rtn_hits_min"][L] = int((q == h.qrange(L)[0]).sum())
        qk = h.p0[k(L, "conv_op/quant_kernel")] / (2 if h.bits(L) == 4 else 1)
        assert np.array_equal(q, qk.reshape(q.shape)), (L, qk.shape)
    OUT.mkdir(parents=True, exist_ok=True)
    listing = "\n".join(f"  chunk{i + 1:02d}.txt: {NAME[L]} rows {a}-{b - 1}" for i, (L, a, b) in enumerate(CHUNKS))
    (OUT / "task.txt").write_text(TASK.format(fp_val=fp_val, q_val=q_val, n=len(CHUNKS), listing=listing))
    for i, (L, a, b) in enumerate(CHUNKS):
        txt = f"CHUNK {i + 1}/{len(CHUNKS)}: {NAME[L]} rows {a}-{b - 1}\n" + "\n".join(dump(h, L, a, b)) + "\n"
        (OUT / f"chunk{i + 1:02d}.txt").write_text(txt)
        print(f"chunk{i + 1:02d} {NAME[L]:5s} {a:2d}-{b - 1:2d} {len(txt):7,d} chars")
    Path(f"{ROOT}/hailo/work/task_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
