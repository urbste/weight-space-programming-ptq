"""The head rule found by GPT-6.2-Sol and GPT-6.2-Astra in P1, computed exactly in code.

python analysis/head_offset.py   -> results/head_offset.json

fc computes logits z_i = sum_j W_ij a_j + b_i with a_j = ReLU(conv4 output j) averaged over positions. Two exact
invariances give every fc column j two free parameters at no cost:
  1. Shared offset: W_ij -> W_ij + c_j adds c_j a_j to EVERY logit, so the argmax does not change.
  2. Rescaling: ReLU is positively homogeneous, so multiplying conv4 row j (its scale and its bias) by r_j > 0 and
     fc column j by 1/r_j leaves the network unchanged. conv4's integer codes stay the same.
With fixed int4 fc row scales s_i, column j is quantized as q_ij = clip(round((W_ij + c_j) / (r_j s_i))), the fc
weight seen by the original a_j is r_j s_i q_ij, and (r_j, c_j) minimize the class-dependent error
sum_i (r_j s_i q_ij - W_ij - c_j)^2 on a grid. No data is used.
"""
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "llm"), str(ROOT / "analysis")]
os.chdir(ROOT)
import simple_baselines as sb  # noqa: E402

R_GRID = np.linspace(0.3, 1.5, 121)


def head_offset(ql, fl, r_grid=R_GRID, n_c=81):
    """Return a copy of ql with conv4 rows rescaled and fc re-quantized with per-column offsets."""
    out = copy.deepcopy(ql)
    w = fl["fc"]["weight"].astype(np.float64)                  # classes x features
    s = ql["fc"]["scale"].astype(np.float64)                   # one scale per class row
    q = np.empty_like(ql["fc"]["q"])
    r_best = np.ones(w.shape[1])
    for j in range(w.shape[1]):
        col, best = w[:, j], (np.inf, 1.0, 0.0, None)
        for r in r_grid:
            step = r * s                                       # grid spacing of class i in column j
            for c in np.linspace(-0.5, 0.5, n_c) * step.max() + 0.0:
                qq = np.clip(np.rint((col + c) / step), -sb.QMAX, sb.QMAX)
                e = step * qq - col
                err = ((e - e.mean()) ** 2).sum()              # only the class-dependent part counts
                if err < best[0]:
                    best = (err, r, c, qq)
        r_best[j], q[:, j] = best[1], best[3]
    out["fc"]["q"] = q.astype(np.int32)
    out["fc"]["scale"] = s.astype(np.float32)
    # fc now holds W/r per column: compensate by scaling conv4 row j (scale and bias) by r_j
    out["conv4"]["scale"] = (ql["conv4"]["scale"] * r_best).astype(np.float32)
    out["conv4"]["bias"] = (ql["conv4"]["bias"] * r_best).astype(np.float32)
    return out, r_best


def acc(q):
    return round(float((sb.test_preds(q) == sb.YT).mean() * 100), 2)


def main():
    mu = sb.bn_input_means(sb.bn_stats())
    res = {}
    kb = sb.kb(sb.FL, sb.Q0)
    for name, base in (("rtn", sb.Q0), ("kb", kb)):
        h, r = head_offset(base, sb.FL)
        res[name] = acc(base)
        res[f"{name}+head"] = acc(h)
        res[f"{name}+head_ci"] = sb.boot_ci(sb.test_preds(h) == sb.YT)
        hb = sb.bias_correct_equiv(h, sb.FL, mu)
        res[f"{name}+head+bc_bn"] = acc(hb)
        res[f"{name}+bc_bn"] = acc(sb.bias_correct(base, sb.FL, mu))
        res[f"{name}_r_percentiles"] = [round(float(v), 3) for v in np.percentile(r, [0, 50, 100])]
        print(name, {k: v for k, v in res.items() if k.startswith(name)})
        if name == "kb":
            res["paired_kb+head-kb"] = sb.paired(sb.test_preds(h) == sb.YT, sb.test_preds(base) == sb.YT)
    Path("results/head_offset.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
