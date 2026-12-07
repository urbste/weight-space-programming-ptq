"""Simple PTQ baselines, controls and confidence intervals for the int4 comparison.

python analysis/simple_baselines.py   -> results/simple_baselines.json

1. Standard data-free PTQ recipes that a practitioner would try first, all weights-only int4, per-row symmetric:
   per-tensor RTN, per-row RTN, per-row MSE-optimal scale search, DFQ (cross-layer equalization + bias
   correction from BatchNorm statistics only, Nagel et al. 2019), bias correction from BN statistics alone, and
   the data-free stacks kernel balancing + BN bias correction and MSE scale + kernel balancing.
2. Controls for the LLM edits: the same number of random near-tie flips per layer as the LLM made, and kernel
   balancing that picks a random same-sign weight instead of the cheapest one.
3. Paired bootstrap 95% confidence intervals of test accuracy and exact McNemar tests on the 10k test images.
"""
import copy
import json
import os
import sys
from math import comb
from pathlib import Path

import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "llm")]
os.chdir(ROOT)
from eval_fp32_direct import build, parse_rows  # noqa: E402
from eval_layerwise import chunk_blocks  # noqa: E402
from eval_llm import apply_edits, parse_edits  # noqa: E402
from evaluate import evaluate, get_data, predict  # noqa: E402
from ptq_eval import load_layers  # noqa: E402
from quant import LAYERS, dequantize, load_npz  # noqa: E402
from reference_methods import fc_row_balance, kernel_balance  # noqa: E402
from squant_ref import squant_layer  # noqa: E402

QMAX = 7
CONVS = ("conv1", "conv2", "conv3", "conv4")
FL = load_layers("exports/float32_folded.npz")
Q0 = load_layers("exports/rtn_int4.npz")
REF = np.load("exports/fp32_test_preds.npy")
VAL_IDX = np.load("exports/val_idx.npy")
SD, _ = load_npz("checkpoints/small_e500.npz")
D = get_data(VAL_IDX)
XT, YT = D["test"]
RNG = np.random.default_rng(0)


def bshape(w):
    return (-1,) + (1,) * (w.ndim - 1)


def rows(w):
    return w.reshape(w.shape[0], -1)


# ------------------------------------------------------------------------------------------- quantizers
def quantize_at(fl, scales):
    """Round every layer of fl at the given per-row scales (layer -> array)."""
    out = {}
    for n in LAYERS:
        w, s = fl[n]["weight"], scales[n].astype(np.float32)
        out[n] = {"q": np.clip(np.rint(w / s.reshape(bshape(w))), -QMAX, QMAX).astype(np.int32),
                  "scale": s, "bias": fl[n]["bias"].copy()}
    return out


def rtn_scales(fl):
    return {n: np.maximum(np.abs(rows(fl[n]["weight"])).max(1) / QMAX, 1e-12) for n in LAYERS}


def per_tensor_scales(fl):
    return {n: np.full(fl[n]["weight"].shape[0], np.abs(fl[n]["weight"]).max() / QMAX) for n in LAYERS}


def mse_scales(fl, grid=np.linspace(0.5, 1.0, 201)):
    """Per-row scale that minimizes the weight MSE, searched on a grid of clipping ratios."""
    out = {}
    for n in LAYERS:
        w = rows(fl[n]["weight"]).astype(np.float64)
        smax = np.abs(w).max(1) / QMAX
        s = smax[:, None] * grid[None]                                           # rows x grid
        err = ((w[:, None, :] - s[..., None] * np.clip(np.rint(w[:, None, :] / s[..., None]), -QMAX, QMAX)) ** 2).sum(2)
        out[n] = smax * grid[err.argmin(1)]
    return out


# ------------------------------------------------------------------------- DFQ from BatchNorm statistics
def bn_stats():
    """Mean and std of each folded conv pre-activation as BatchNorm assumes them: N(beta, gamma^2)."""
    return {f"conv{i}": (SD[f"bn{i}.bias"].astype(np.float64), np.abs(SD[f"bn{i}.weight"].astype(np.float64)))
            for i in range(1, 5)}


def relu_mean(m, s):
    """E[max(0, z)] for z ~ N(m, s^2) (clipped Gaussian)."""
    s = np.maximum(s, 1e-12)
    return m * norm.cdf(m / s) + s * norm.pdf(m / s)


def cross_layer_equalize(fl, stats, iters=20):
    """DFQ cross-layer equalization for conv1-conv2-conv3-conv4-fc (ReLU, max- and average-pooling commute with
    positive per-channel scaling). Returns the equalized float layers and the rescaled BN statistics."""
    fl = copy.deepcopy(fl)
    stats = {k: (m.copy(), s.copy()) for k, (m, s) in stats.items()}
    pairs = (("conv1", "conv2"), ("conv2", "conv3"), ("conv3", "conv4"), ("conv4", "fc"))
    for _ in range(iters):
        for a, b in pairs:
            wa, wb = fl[a]["weight"].astype(np.float64), fl[b]["weight"].astype(np.float64)
            r1 = np.abs(rows(wa)).max(1)
            r2 = np.abs(wb).max(axis=(0, 2, 3)) if wb.ndim == 4 else np.abs(wb).max(0)
            s = np.sqrt(r1 * r2) / np.maximum(r2, 1e-12)                       # W_a /= s, W_b *= s
            fl[a]["weight"] = (wa / s.reshape(bshape(wa))).astype(np.float32)
            fl[a]["bias"] = (fl[a]["bias"] / s).astype(np.float32)
            fl[b]["weight"] = (wb * (s.reshape(1, -1, 1, 1) if wb.ndim == 4 else s[None])).astype(np.float32)
            m, sd = stats[a]
            stats[a] = (m / s, sd / s)
    return fl, stats


def bn_input_means(stats):
    """Per-input-channel mean of every layer's input, predicted from BN statistics only (DFQ). The image input is
    normalized per channel, so its mean is 0. Max-pooling is ignored, as in DFQ."""
    mu = {"conv1": np.zeros(3)}
    for i, n in enumerate(LAYERS[1:], start=1):
        m, s = stats[f"conv{i}"]
        mu[n] = relu_mean(m, s)
    return mu


def bias_correct(ql, fl, mu):
    """b <- b - sum_c (sum_k dW_ock) mu_c with dW = dequantized - float weights."""
    out = copy.deepcopy(ql)
    for n in LAYERS:
        dw = (ql[n]["q"] * ql[n]["scale"].reshape(bshape(ql[n]["q"]))).astype(np.float64) - fl[n]["weight"]
        shift = (dw.sum((2, 3)) if dw.ndim == 4 else dw) @ mu[n]
        out[n]["bias"] = (ql[n]["bias"] - shift).astype(np.float32)
    return out


def bias_correct_equiv(ql, fl, mu, base=None):
    """bias_correct for a network whose conv4 rows were rescaled by r > 0 (scale and bias) with fc compensating,
    as the GPT P1 runs do. Exact ReLU homogeneity makes fl with conv4 *= r, fc /= r an equivalent float network,
    and the fc input means scale by r. Without rescaling this is bias_correct."""
    base = Q0 if base is None else base
    r = ql["conv4"]["scale"].astype(np.float64) / base["conv4"]["scale"]
    if np.allclose(r, 1, rtol=1e-3):
        return bias_correct(ql, fl, mu)
    ref, m = copy.deepcopy(fl), dict(mu)
    ref["conv4"]["weight"] = fl["conv4"]["weight"] * r.reshape(bshape(fl["conv4"]["weight"]))
    ref["conv4"]["bias"] = fl["conv4"]["bias"] * r
    ref["fc"]["weight"] = fl["fc"]["weight"] / r[None, :]
    m["fc"] = mu["fc"] * r
    return bias_correct(ql, ref, m)


def kb(fl, ql, layers=CONVS):
    return kernel_balance(fl, ql, list(layers), 4)


def squant_kc(fl, ql):
    out = copy.deepcopy(ql)
    for n in LAYERS:
        out[n]["q"] = squant_layer(fl[n]["weight"], ql[n]["scale"], QMAX).astype(np.int32)
    return out


# -------------------------------------------------------------------------------------------- controls
def errors(fl, ql, n):
    w = fl[n]["weight"].astype(np.float64)
    return ql[n]["q"] - w / ql[n]["scale"].reshape(bshape(w)).astype(np.float64)


def random_near_tie_flips(fl, ql, counts, thr, rng):
    """Flip counts[layer] random weights with |e| >= thr to their other neighbouring integer."""
    out = copy.deepcopy(ql)
    for n, k in counts.items():
        e = errors(fl, ql, n).ravel()
        q = out[n]["q"].ravel().copy()
        cand = np.where((np.abs(e) >= thr) & (np.abs(q - np.sign(e)) <= QMAX))[0]
        pick = rng.choice(cand, size=min(k, len(cand)), replace=False)
        q[pick] -= np.sign(e[pick]).astype(np.int32)
        out[n]["q"] = q.reshape(out[n]["q"].shape)
    return out


def random_choice_kb(fl, ql, rng, layers=CONVS, tol=0.5):
    """Kernel balancing that flips a random weight with the sign of the kernel sum, not the cheapest one."""
    out = copy.deepcopy(ql)
    for n in layers:
        e = errors(fl, ql, n)
        o, c = e.shape[:2]
        q = out[n]["q"].reshape(o * c, 9).copy()
        u = q - e.reshape(o * c, 9)
        for g in range(o * c):
            for _ in range(9):
                d = (q[g] - u[g]).sum()
                if abs(d) <= tol:
                    break
                sg = np.sign(d)
                cand = np.where(((q[g] - u[g]) * sg > 0) & (np.abs(q[g] - sg) <= QMAX))[0]
                if len(cand) == 0:
                    break
                q[g, rng.choice(cand)] -= int(sg)
        out[n]["q"] = q.reshape(out[n]["q"].shape)
    return out


# ------------------------------------------------------------------------------------------ statistics
def test_preds(ql):
    return predict(dequantize(ql), XT)


def boot_ci(correct, n_boot=2000, seed=1):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(correct), size=(n_boot, len(correct)))
    accs = correct[idx].mean(1) * 100
    return [round(float(np.percentile(accs, 2.5)), 2), round(float(np.percentile(accs, 97.5)), 2)]


def paired(ca, cb, n_boot=2000, seed=2):
    """Accuracy difference a - b with paired bootstrap 95% CI and exact two-sided McNemar p-value."""
    rng = np.random.default_rng(seed)
    d = ca.astype(np.int8) - cb.astype(np.int8)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(1) * 100
    b, c = int((d == 1).sum()), int((d == -1).sum())
    n, k = b + c, min(b, c)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return {"diff_pp": round(float(d.mean() * 100), 2),
            "ci95": [round(float(np.percentile(boots, 2.5)), 2), round(float(np.percentile(boots, 97.5)), 2)],
            "only_a": b, "only_b": c, "mcnemar_p": float(f"{p:.3g}")}


def llm_networks():
    out = {}
    for m in ("opus", "sonnet"):
        out[f"{m}_p1"], _ = apply_edits(Q0, parse_edits(Path(f"llm/replies/{m}_int4.txt").read_text()), 4)
    blocks = chunk_blocks(Path("llm/layerwise/replies/opus_int4.txt").read_text())
    out["opus_p2"], _ = apply_edits(Q0, [l for k in sorted(blocks) for l in blocks[k]], 4)
    _, rws, bad = parse_rows(Path("llm/fp32_bn/reply_fable.txt").read_text())
    out["fable_p4"], _, _ = build(Q0, rws, bad)
    return out


def changed(ql, base=Q0):
    return {n: int((ql[n]["q"] != base[n]["q"]).sum()) for n in LAYERS}


def main():
    res = {"methods": {}, "controls": {}, "paired": {}}
    correct = {}

    def run(key, ql, data, note, base=Q0):
        r, pt = evaluate(dequantize(ql), VAL_IDX, REF)
        ok = pt == YT
        correct[key] = ok
        res["methods"][key] = {"val": r["val"], "test": r["test"], "test_ci95": boot_ci(ok),
                               "agree_fp32": r["agree_fp32"], "data": data, "note": note,
                               "codes_changed": int(sum(changed(ql, base).values())) if base is not None else None}
        print(f"{key:28s} val {r['val']:6.2f} test {r['test']:6.2f} {res['methods'][key]['test_ci95']}  {note}")

    r, pt = evaluate(FL, VAL_IDX, REF)
    correct["float"] = pt == YT
    res["methods"]["float"] = {"val": r["val"], "test": r["test"], "test_ci95": boot_ci(correct["float"]),
                               "data": "-", "note": "FP32"}

    stats = bn_stats()
    mu_bn = bn_input_means(stats)
    sc_mse = mse_scales(FL)
    q_mse = quantize_at(FL, sc_mse)
    q_kb = kb(FL, Q0)

    run("rtn_tensor", quantize_at(FL, per_tensor_scales(FL)), "none", "per-tensor RTN", base=None)
    run("rtn", Q0, "none", "per-row RTN (max)")
    run("rtn_mse", q_mse, "none", "per-row MSE-optimal scale (clipping search)", base=None)
    run("bc_bn", bias_correct(Q0, FL, mu_bn), "BN stats", "RTN + bias correction from BN statistics only")
    fl_cle, st_cle = cross_layer_equalize(FL, stats)
    q_cle = quantize_at(fl_cle, rtn_scales(fl_cle))
    run("cle", q_cle, "none", "cross-layer equalization + RTN", base=None)
    run("dfq", bias_correct(q_cle, fl_cle, bn_input_means(st_cle)), "BN stats",
        "DFQ: CLE + RTN + BN bias correction", base=None)
    run("kb", q_kb, "none", "exact kernel balancing (conv)")
    run("kb_fc", fc_row_balance(FL, q_kb, 4), "none", "kernel balancing conv + fc rows")
    run("squant_kc", squant_kc(FL, Q0), "none", "SQuant-K+C")
    run("kb_bc_bn", bias_correct(q_kb, FL, mu_bn), "BN stats", "kernel balancing + BN bias correction (data-free)")
    run("mse_kb", kb(FL, q_mse), "none", "MSE scales + kernel balancing", base=None)
    run("mse_kb_bc_bn", bias_correct(kb(FL, q_mse), FL, mu_bn), "BN stats",
        "MSE scales + kernel balancing + BN bias correction", base=None)

    llm = llm_networks()
    run("opus_p1", llm["opus_p1"], "none", "LLM: Opus 5.5 P1 (by hand)")
    run("sonnet_p1", llm["sonnet_p1"], "none", "LLM: Sonnet 5.5 P1 (by hand)")
    run("opus_p2", llm["opus_p2"], "none", "LLM: Opus 5.5 P2 (by hand)")
    run("fable_p4", llm["fable_p4"], "none", "LLM: Fable 5.2 P4 (by hand)", base=None)
    run("opus_p2_bc_bn", bias_correct(llm["opus_p2"], FL, mu_bn), "BN stats",
        "LLM: Opus 5.5 P2 edits + BN bias correction (in code)")
    run("fable_p4_bc_bn", bias_correct(llm["fable_p4"], FL, mu_bn), "BN stats",
        "LLM: Fable 5.2 P4 network + BN bias correction (in code)", base=None)
    for extra in sorted(r for r in Path("runs").glob("*/reply.txt") if (r.parent / "audit.json").exists()):
        proto = extra.parent.name.split("_")[0]
        try:
            text = extra.read_text(encoding="utf-8", errors="replace")
            if proto == "p1":
                ql, _ = apply_edits(Q0, parse_edits(text), 4)
            elif proto == "p2":
                bl = chunk_blocks(text)
                ql, _ = apply_edits(Q0, [l for k in sorted(bl) for l in bl[k]], 4)
            else:
                _, rws, bad = parse_rows(text)
                ql, _, _ = build(Q0, rws, bad)
        except Exception as ex:  # noqa: BLE001  an unfinished run is reported, not fatal
            print("skip", extra, ex)
            continue
        run(f"run:{extra.parent.name}", ql, "none", f"new run {extra.parent.name}", base=Q0 if proto in ("p1", "p2") else None)
        bc = bias_correct_equiv(ql, FL, mu_bn) if proto in ("p1", "p2") else bias_correct(ql, FL, mu_bn)
        run(f"run_bc:{extra.parent.name}", bc, "BN stats",
            f"new run {extra.parent.name} + BN bias correction", base=None)

    # --- controls: same per-layer edit budget as the LLM, random near-tie weights
    e_kb = np.concatenate([np.abs(errors(FL, Q0, n)[q_kb[n]["q"] != Q0[n]["q"]]) for n in CONVS])
    thr = float(np.percentile(e_kb, 10))
    res["controls"]["near_tie_threshold"] = round(thr, 3)
    budgets = {"opus_p1": changed(llm["opus_p1"]), "sonnet_p1": changed(llm["sonnet_p1"]),
               "opus_p2": changed(llm["opus_p2"])}
    for key, cnt in budgets.items():
        cnt = {n: k for n, k in cnt.items() if k}
        seeds = 30 if key.endswith("p1") else 20
        accs = [float((test_preds(random_near_tie_flips(FL, Q0, cnt, thr, RNG)) == YT).mean() * 100)
                for _ in range(seeds)]
        llm_acc = res["methods"][key]["test"]
        res["controls"][f"random_flips_{key}"] = {
            "budget": cnt, "seeds": seeds, "mean": round(float(np.mean(accs)), 2), "std": round(float(np.std(accs)), 2),
            "min": round(min(accs), 2), "max": round(max(accs), 2), "llm": llm_acc,
            "llm_beats": int(sum(a < llm_acc for a in accs))}
        print("control", key, res["controls"][f"random_flips_{key}"])
    accs = [float((test_preds(random_choice_kb(FL, Q0, RNG)) == YT).mean() * 100) for _ in range(10)]
    res["controls"]["kb_random_choice"] = {"seeds": 10, "mean": round(float(np.mean(accs)), 2),
                                           "std": round(float(np.std(accs)), 2),
                                           "min": round(min(accs), 2), "max": round(max(accs), 2)}
    print("control kb_random_choice", res["controls"]["kb_random_choice"])

    # --- paired comparisons on the test set
    for a, b in (("opus_p2", "rtn"), ("opus_p2", "kb"), ("opus_p2", "rtn_mse"), ("opus_p2", "dfq"),
                 ("opus_p2", "kb_bc_bn"), ("opus_p2_bc_bn", "kb_bc_bn"), ("opus_p2_bc_bn", "opus_p2"), ("opus_p1", "rtn"), ("sonnet_p1", "rtn"), ("fable_p4", "rtn"),
                 ("fable_p4", "rtn_mse"), ("rtn_mse", "rtn"), ("dfq", "rtn")):
        res["paired"][f"{a}-{b}"] = paired(correct[a], correct[b])
        print("paired", a, b, res["paired"][f"{a}-{b}"])
    for k in [k for k in correct if k.startswith("run:")]:
        for b in ("rtn", "rtn_mse", "dfq", "kb", "squant_kc", "kb_bc_bn", "opus_p2"):
            res["paired"][f"{k}-{b}"] = paired(correct[k], correct[b])
    for k in [k for k in correct if k.startswith("run_bc:")]:
        for b in ("kb_bc_bn", "opus_p2_bc_bn"):
            res["paired"][f"{k}-{b}"] = paired(correct[k], correct[b])

    Path("results/simple_baselines.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
