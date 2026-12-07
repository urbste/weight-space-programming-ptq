"""Ablation of new P1/P2 runs (runs/p1_*, runs/p2_*): which edits carry the gain?

python analysis/edit_ablation.py   -> results/edit_ablation.json

Per run: test accuracy of all edits, conv integer edits only, and the remaining edits only (scales, biases, fc);
per conv layer the overlap with exact kernel balancing and the mean |E|; for the head the conv4 scale ratios and the
split of the effective fc weight error into a per-feature offset shared by all classes (which adds the same value to
every logit and cannot change the argmax) and the class-dependent rest.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "llm"), str(ROOT / "analysis")]
os.chdir(ROOT)
import simple_baselines as sb  # noqa: E402
from eval_layerwise import chunk_blocks  # noqa: E402
from eval_llm import apply_edits, parse_edits  # noqa: E402

CONVS = ("conv1", "conv2", "conv3", "conv4")


def acc(q):
    return round(float((sb.test_preds(q) == sb.YT).mean() * 100), 2)


def mean_abs_E(q, n):
    return round(float(np.abs(sb.errors(sb.FL, q, n).sum((2, 3))).mean()), 3)


def main():
    kb = sb.kb(sb.FL, sb.Q0)
    out = {}
    for reply in sorted(r for r in Path("runs").glob("p[12]_*/reply.txt") if (r.parent / "audit.json").exists()):
        text = reply.read_text(encoding="utf-8", errors="replace")
        if reply.parent.name.startswith("p1"):
            lines = parse_edits(text)
        else:
            bl = chunk_blocks(text)
            lines = [l for k in sorted(bl) for l in bl[k]]
        conv = [l for l in lines if l.split()[0] in ("Q", "K") and l.split()[1] in CONVS]
        rest = [l for l in lines if l not in conv]
        qa, _ = apply_edits(sb.Q0, lines, 4)
        qc, _ = apply_edits(sb.Q0, conv, 4)
        qr, _ = apply_edits(sb.Q0, rest, 4)
        res = {"edit_lines": len(lines), "acc_all": acc(qa), "acc_conv_codes": acc(qc), "acc_rest": acc(qr),
               "layers": {}}
        for n in CONVS:
            ch, ck = qc[n]["q"] != sb.Q0[n]["q"], kb[n]["q"] != sb.Q0[n]["q"]
            res["layers"][n] = {"changed": int(ch.sum()), "kb_changed": int(ck.sum()),
                                "same_as_kb": int((ch & ck & (qc[n]["q"] == kb[n]["q"])).sum()),
                                "mean_abs_E": {"rtn": mean_abs_E(sb.Q0, n), "llm": mean_abs_E(qc, n),
                                               "kb": mean_abs_E(kb, n)}}
        r = qa["conv4"]["scale"] / sb.Q0["conv4"]["scale"]
        if not np.allclose(r, 1):
            wf = sb.FL["fc"]["weight"].astype(np.float64)
            eff = qa["fc"]["q"] * qa["fc"]["scale"][:, None] * r[None, :]   # fc as seen by the float conv4 output
            d, d0 = eff - wf, sb.Q0["fc"]["q"] * sb.Q0["fc"]["scale"][:, None] - wf
            res["head"] = {
                "conv4_scale_ratio": [round(float(v), 3) for v in np.percentile(r, [0, 50, 100])],
                "conv4_bias_scaled_like_weights": bool(np.allclose(qa["conv4"]["bias"] / sb.Q0["conv4"]["bias"], r,
                                                                   rtol=1e-2)),
                "fc_err_rms": round(float(np.sqrt((d ** 2).mean())), 4),
                "fc_err_shared_offset_rms": round(float(np.sqrt((d.mean(0) ** 2).mean())), 4),
                "fc_err_class_dependent_rms": round(float(np.sqrt(((d - d.mean(0)) ** 2).mean())), 4),
                "rtn_fc_err_class_dependent_rms": round(float(np.sqrt(((d0 - d0.mean(0)) ** 2).mean())), 4)}
        out[reply.parent.name] = res
        print(reply.parent.name, json.dumps(res))
    Path("results/edit_ablation.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
