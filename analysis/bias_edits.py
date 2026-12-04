"""How good are the bias edits (B lines) of P1/P2 runs? Compares each run's bias changes with the exact bias
correction for its own integer weights, and ablates codes vs. biases.

python analysis/bias_edits.py   -> results/bias_edits.json

For every run in runs/p1_*, runs/p2_* with B edits, per layer: correlation and slope of the LLM's bias change
against the bias change of exact bias correction (input means from BN statistics, and measured on validation
images), and test accuracy of: codes only (biases reset to RTN), the LLM's network, codes + exact BN bias correction.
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
from eval_layerwise import chunk_blocks  # noqa: E402
from eval_llm import apply_edits, parse_edits  # noqa: E402
from evaluate import get_data  # noqa: E402
from quant import LAYERS, conv3x3, dequantize, maxpool2, relu  # noqa: E402


def measured_means():
    """Per-input-channel mean of every layer's float input on the 5k validation images."""
    xv, _ = get_data(sb.VAL_IDX)["val"]
    L, mu = sb.FL, {n: [] for n in LAYERS}
    for i in range(0, len(xv), 500):
        x = xv[i:i + 500]
        a1 = relu(conv3x3(x, L["conv1"]["weight"], L["conv1"]["bias"]))
        a2 = maxpool2(relu(conv3x3(a1, L["conv2"]["weight"], L["conv2"]["bias"])))
        a3 = maxpool2(relu(conv3x3(a2, L["conv3"]["weight"], L["conv3"]["bias"])))
        a4 = relu(conv3x3(a3, L["conv4"]["weight"], L["conv4"]["bias"]))
        for n, a in zip(LAYERS, (x, a1, a2, a3, a4.mean((2, 3)))):
            mu[n].append(a.mean((0, 2, 3)) if a.ndim == 4 else a.mean(0))
    return {n: np.mean(v, 0) for n, v in mu.items()}


def test_acc(q):
    return round(float((sb.test_preds(q) == sb.YT).mean() * 100), 2)


def main():
    mu_bn, mu_meas = sb.bn_input_means(sb.bn_stats()), measured_means()
    out = {}
    for reply in sorted(r for r in Path("runs").glob("p[12]_*/reply.txt") if (r.parent / "audit.json").exists()):
        text = reply.read_text(encoding="utf-8", errors="replace")
        if reply.parent.name.startswith("p1"):
            lines = parse_edits(text)
        else:
            bl = chunk_blocks(text)
            lines = [l for k in sorted(bl) for l in bl[k]]
        q, _ = apply_edits(sb.Q0, lines, 4)
        codes = copy.deepcopy(q)
        # a run may rescale conv4 rows (scale and bias by r, fc compensates): that bias change is not a correction
        r = q["conv4"]["scale"].astype(np.float64) / sb.Q0["conv4"]["scale"]
        b0 = {n: sb.Q0[n]["bias"] * (r if n == "conv4" else 1) for n in LAYERS}
        for n in LAYERS:
            codes[n]["bias"] = b0[n].astype(np.float32)
        exact_bn = sb.bias_correct_equiv(codes, sb.FL, mu_bn)
        exact_meas = sb.bias_correct_equiv(codes, sb.FL, mu_meas)
        per_layer = {}
        for n in LAYERS:
            ch = np.abs(q[n]["bias"] - b0[n]) > 1e-4 * (1 + np.abs(b0[n]))
            if not ch.any():
                continue
            d = (q[n]["bias"] - b0[n])[ch]
            rec = {"rows_edited": int(ch.sum()), "rows": int(len(ch))}
            for tag, ex in (("bn", exact_bn), ("measured", exact_meas)):
                t = (ex[n]["bias"] - b0[n])[ch]
                rec[f"corr_{tag}"] = round(float(np.corrcoef(d, t)[0, 1]), 3) if ch.sum() > 2 else None
                rec[f"slope_{tag}"] = round(float((d @ t) / max(t @ t, 1e-12)), 3)
            per_layer[n] = rec
        if not per_layer:
            continue
        res = {"layers": per_layer, "acc_codes_only": test_acc(codes), "acc_llm": test_acc(q),
               "acc_codes_plus_exact_bn_bc": test_acc(exact_bn)}
        out[reply.parent.name] = res
        print(reply.parent.name, json.dumps(res))
    Path("results/bias_edits.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
