"""P2 input for the depthwise-separable net: the SmallCNN P2 task text (llm/make_prompts.py HEADER, transformed as in
llm/make_layerwise.py), with only the network description, the dump format and the edit lines for the new layer
types changed. One layer type per chunk; large pointwise layers are split into row groups of about the SmallCNN
chunk size (<= ~27k characters).

python depthwise/make_p2_dw.py   -> llm/dwsep/int4/{task.txt, chunk01.txt ...}
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "llm"), str(ROOT / "depthwise")]
from gate_dw import LAYERS, QMAX, fold, quantize_at, rtn_scales  # noqa: E402
from make_layerwise import PROTOCOL  # noqa: E402
from make_prompts import HEADER, IC_PER_LINE, fmt_u  # noqa: E402

PER_LINE = 16
ROWS_PER_CHUNK = {"stem": 24, "dw1": 24, "pw1": 48, "dw2": 48, "pw2": 48, "dw3": 96, "pw3": 32, "fc": 10}

NETWORK_OLD = HEADER[HEADER.index("NETWORK\n"):HEADER.index("{bits}-BIT FORMAT")]
NETWORK = """\
NETWORK
Input: 3x32x32 RGB image, normalized per channel with mean (0.4914, 0.4822, 0.4465), std (0.2470, 0.2435, 0.2616).
  stem: Conv2d 3->24, 3x3, padding 1, bias, then ReLU
  dw1:  depthwise Conv2d 24->24, 3x3, padding 1, groups 24 (output channel c reads only input channel c), bias, then ReLU
  pw1:  pointwise Conv2d 24->48, 1x1, bias, then ReLU, then MaxPool 2x2
  dw2:  depthwise Conv2d 48->48, 3x3, padding 1, groups 48, bias, then ReLU
  pw2:  pointwise Conv2d 48->96, 1x1, bias, then ReLU, then MaxPool 2x2
  dw3:  depthwise Conv2d 96->96, 3x3, padding 1, groups 96, bias, then ReLU
  pw3:  pointwise Conv2d 96->128, 1x1, bias, then ReLU, then global average pooling
  fc:   Linear 128->10 (logits; prediction = argmax)
The network was trained with BatchNorm after every conv; BatchNorm has been folded into the conv weights and
biases, so the network above is complete as written.

"""
DUMP_OLD_TAIL = HEADER[HEADER.index("conv layers: values are grouped"):HEADER.index("EDIT LANGUAGE")]
DUMP_TAIL = """\
3x3 layers (stem, dw1-dw3): values are grouped per input channel; each group is "c<i>:" followed by the 3x3 kernel
in row-major order (position p = 3*kh + kw, 0..8). A depthwise row has one group, c0 (its own input channel).
Long rows are split over several lines (c0-c7, c8-c15, ...).
1x1 layers (pw1-pw3) and fc: values are the input channels / features in order, split over lines of 16 ("i0:" marks
the first index on the line).
Rows whose float weights are all zero are given with scale 1 and all codes 0.

"""
EDIT_OLD = HEADER[HEADER.index("  Q <layer> <row> <in_ch>"):HEADER.index("  S <layer> <row> <scale>")]
EDIT = """\
  Q <layer> <row> <in_ch> <pos> <code>     set one code of a 3x3 layer (stem, dw1-dw3; depthwise: in_ch 0)
  Q <layer> <row> <in> <code>              set one code of a 1x1 layer (pw1-pw3) or fc
  K <layer> <row> <in_ch> <9 codes>        replace a whole 3x3 kernel (stem, dw1-dw3)
  R <layer> <row> <codes>                  replace a whole row of a 1x1 layer or fc (24/48/96 codes for pw1/pw2/pw3,
                                           128 for fc)
"""


def dump(fl, ql, name, r0, r1):
    w, q, scale, bias = fl[name]["weight"], ql[name]["q"], ql[name]["scale"], ql[name]["bias"]
    lines = [f"## {name} rows {r0}-{r1 - 1}"]
    for r in range(r0, r1):
        u = (w[r] / scale[r]).tolist()
        qq = q[r].tolist()
        lines.append(f"{name} r{r} scale {float(scale[r]):.6g} bias {float(bias[r]):.4f}")
        if w.ndim == 4 and w.shape[-1] == 3:
            nin = w.shape[1]
            for tag, vals, f in (("u", u, lambda v: fmt_u(v, 4)), ("q", qq, str)):
                for c0 in range(0, nin, IC_PER_LINE):
                    grp = [f"c{c}: " + " ".join(f(x) for x in [v for row in vals[c] for v in row])
                           for c in range(c0, min(nin, c0 + IC_PER_LINE))]
                    lines.append(f"{name} r{r} {tag}  " + " | ".join(grp))
        else:
            flat = lambda a: np.asarray(a).reshape(-1).tolist()  # noqa: E731
            for tag, vals, f in (("u", flat(u), lambda v: fmt_u(v, 4)), ("q", flat(qq), str)):
                for i0 in range(0, len(vals), PER_LINE):
                    lines.append(f"{name} r{r} {tag}  i{i0}: " + " ".join(f(x) for x in vals[i0:i0 + PER_LINE]))
    return lines


def main():
    fl = fold()
    ql = quantize_at(fl, rtn_scales(fl))
    gate = json.loads((ROOT / "results/dwsep_gate.json").read_text())["methods"]
    out = ROOT / "llm/dwsep/int4"
    out.mkdir(parents=True, exist_ok=True)
    chunks = []
    for name in LAYERS:
        n = ql[name]["q"].shape[0]
        for r0 in range(0, n, ROWS_PER_CHUNK[name]):
            r1 = min(n, r0 + ROWS_PER_CHUNK[name])
            chunks.append((name, r0, r1, dump(fl, ql, name, r0, r1)))

    head = HEADER.format(bits=4, qmax=QMAX, fp32_val=gate["float"]["val"], rtn_val=gate["rtn"]["val"])
    for old, new in ((NETWORK_OLD, NETWORK), (DUMP_OLD_TAIL, DUMP_TAIL), (EDIT_OLD, EDIT)):
        old = old.format(bits=4, qmax=QMAX) if "{" in old else old
        assert old in head, old[:60]
        head = head.replace(old, new)
    # the P2 transformation of llm/make_layerwise.py
    head = head.replace("DUMP FORMAT (below)", "DUMP FORMAT (in the chunk files)")
    head = head.replace("must fit in a single response, so spend your effort on the edits you expect to matter most.",
                        "is spread over one response per chunk (see below).")
    head = head.replace("A short explanation (a few sentences) of what you changed and why, then\nBEGIN\n"
                        "<edit lines, one per line>\nEND\nTOOLS USED: <every tool call you made>\n",
                        "Per chunk, as described under DELIVERY IN CHUNKS.\n")
    listing = "\n".join(f"  chunk{k + 1:02d}.txt: {n} rows {a}-{b - 1}" for k, (n, a, b, _) in enumerate(chunks))
    (out / "task.txt").write_text(head + PROTOCOL.format(n=len(chunks), listing=listing))
    for k, (n, a, b, lines) in enumerate(chunks):
        txt = f"CHUNK {k + 1}/{len(chunks)}: {n} rows {a}-{b - 1}\n" + "\n".join(lines) + "\n"
        (out / f"chunk{k + 1:02d}.txt").write_text(txt)
        print(f"chunk{k + 1:02d}: {n:4s} rows {a:3d}-{b - 1:3d}  {len(txt):7,d} chars  "
              f"longest line {max(map(len, txt.splitlines()))}")
    print("task.txt", len((out / "task.txt").read_text()), "chars")


if __name__ == "__main__":
    main()
