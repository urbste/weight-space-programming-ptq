"""Gate for a second architecture: data-free int4 baselines and the output-error split on the depthwise-separable net.
No LLM is called here. The question is only whether the ranking of the simple methods differs from SmallCNN
(Table 1: CLE < RTN, DFQ ~ BN bias correction << kernel balancing).

python depthwise/gate_dw.py   -> results/dwsep_gate.json

Same int4 format as the paper: symmetric per output row, scale = max|w_row| / 7, BN folded. A depthwise row is one
3x3 kernel (9 weights), a pointwise row is one 1x1 filter over all input channels (24-96 weights).
1. Methods (all data-free): per-tensor RTN, per-row RTN, MSE clipping, bias correction from BN statistics, CLE, DFQ
   (CLE + BN bias correction), kernel balancing on depthwise kernels only, row-sum balancing on pointwise rows only,
   both, both + stem kernels and fc rows, and the balanced networks with BN bias correction.
2. Where the damage is: RTN on one layer type at a time, the rest in float.
3. Output-error split as in Fig. 8 (Sec. 5.2), per layer, on validation images. Inputs of each group are written as
   group mean plus deviation, x = xbar + d, where the group is a 3x3 patch of one channel for depthwise and stem
   kernels, and all input channels at one pixel for pointwise rows and fc. Then dy = s xbar E + s sum e d exactly,
   E = sum of the rounding errors of the group (kernel sum, or row sum). Also the constant part s sum e mu (mu = data
   mean of each input), which is all that bias correction can remove.
"""
import copy
import json
import os
import sys
from math import comb
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "depthwise"), str(ROOT / "llm")]
from data import load_eval  # noqa: E402
from model_dw import DW, LAYERS, POOL_AFTER, PW  # noqa: E402
from reference_methods import balance_groups  # noqa: E402

QMAX, DEV, DEAD_TOL = 7, "cuda", 1e-6
CONV = LAYERS[:-1]
z = np.load(os.environ.get("DWSEP_NPZ", ROOT / "checkpoints/dwsep_e500.npz"))
SD = {k[3:]: z[k] for k in z.files if k.startswith("sd.")}
D = load_eval(z["val_idx"], str(ROOT / "data"))
XV, YV = (torch.from_numpy(a).to(DEV) for a in D["val"])
XT, YT = (torch.from_numpy(a).to(DEV) for a in D["test"])
YT_NP = D["test"][1]


def bshape(w):
    return (-1,) + (1,) * (w.ndim - 1)


def rows(w):
    return w.reshape(w.shape[0], -1)


# --------------------------------------------------------------------------------------------- network
def fold(eps=1e-5):
    out = {}
    for n in CONV:
        w = SD[f"{n}.weight"].astype(np.float64)
        g, b = SD[f"bn_{n}.weight"].astype(np.float64), SD[f"bn_{n}.bias"].astype(np.float64)
        mu, var = SD[f"bn_{n}.running_mean"].astype(np.float64), SD[f"bn_{n}.running_var"].astype(np.float64)
        k = g / np.sqrt(var + eps)
        out[n] = {"weight": w * k[:, None, None, None], "bias": b - mu * k}
    out["fc"] = {"weight": SD["fc.weight"].astype(np.float64), "bias": SD["fc.bias"].astype(np.float64)}
    for n in out:  # dead channels: weight decay left 42 block-2 rows at max|w| < 1e-6 (36 exactly 0); set them to 0
        w = out[n]["weight"]
        w[np.abs(rows(w)).max(1) < DEAD_TOL] = 0.0
    return out


def live_rows(fl, n):
    return np.abs(rows(fl[n]["weight"])).max(1) > 0


def no_dead(fl, scales):
    """Dead (all-zero) rows keep scale 1 and codes 0."""
    return {n: np.where(live_rows(fl, n), s, 1.0) for n, s in scales.items()}


def to_torch(L):
    return {n: (torch.tensor(d["weight"], dtype=torch.float32, device=DEV),
                torch.tensor(d["bias"], dtype=torch.float32, device=DEV)) for n, d in L.items()}


@torch.no_grad()
def forward(T, x, keep=False):
    """T: layer -> (weight, bias) tensors. Returns logits and (if keep) the input of every layer."""
    ins = {}
    for n in CONV:
        if keep:
            ins[n] = x
        w, b = T[n]
        x = torch.relu(F.conv2d(x, w, b, padding=w.shape[-1] // 2, groups=w.shape[0] if n in DW else 1))
        if n in POOL_AFTER:
            x = F.max_pool2d(x, 2)
    x = x.mean((2, 3))
    if keep:
        ins["fc"] = x
    w, b = T["fc"]
    return x @ w.T + b, ins


@torch.no_grad()
def predict(L, x):
    T = to_torch(L)
    return torch.cat([forward(T, x[i:i + 2500])[0].argmax(1) for i in range(0, len(x), 2500)])


def deq(ql):
    return {n: {"weight": d["q"] * d["scale"].reshape(bshape(d["q"])), "bias": d["bias"]} for n, d in ql.items()}


# ------------------------------------------------------------------------------------------ quantizers
def quantize_at(fl, scales):
    return {n: {"q": np.clip(np.rint(fl[n]["weight"] / scales[n].reshape(bshape(fl[n]["weight"]))), -QMAX, QMAX)
                .astype(np.int32), "scale": scales[n].astype(np.float64), "bias": fl[n]["bias"].copy()} for n in fl}


def rtn_scales(fl):
    return no_dead(fl, {n: np.abs(rows(fl[n]["weight"])).max(1) / QMAX for n in fl})


def per_tensor_scales(fl):
    return no_dead(fl, {n: np.full(fl[n]["weight"].shape[0], np.abs(fl[n]["weight"]).max() / QMAX) for n in fl})


def mse_scales(fl, grid=np.linspace(0.5, 1.0, 201)):
    out = {}
    for n in fl:
        w = rows(fl[n]["weight"])
        smax = np.maximum(np.abs(w).max(1) / QMAX, 1e-30)
        s = smax[:, None] * grid[None]
        err = ((w[:, None] - s[..., None] * np.clip(np.rint(w[:, None] / s[..., None]), -QMAX, QMAX)) ** 2).sum(2)
        out[n] = smax * grid[err.argmin(1)]
    return no_dead(fl, out)


def u_of(fl, ql, n):
    return fl[n]["weight"] / ql[n]["scale"].reshape(bshape(fl[n]["weight"]))


def kernel_balance(fl, ql, layers):
    """Balance the rounding-error sum of every spatial kernel (a depthwise row is one 3x3 kernel; a pointwise
    kernel is a single weight, so RTN is already balanced there and nothing changes)."""
    out = copy.deepcopy(ql)
    for n in layers:
        q = out[n]["q"]
        k = q.shape[2] * q.shape[3]
        out[n]["q"] = balance_groups(u_of(fl, ql, n).reshape(-1, k), q.reshape(-1, k), QMAX).reshape(q.shape)
    return out


def row_balance(fl, ql, layers):
    """Balance the rounding-error sum of every output row (a pointwise row has no spatial kernel)."""
    out = copy.deepcopy(ql)
    for n in layers:
        q = out[n]["q"]
        out[n]["q"] = balance_groups(rows(u_of(fl, ql, n)), rows(q), QMAX).reshape(q.shape)
    return out


# ------------------------------------------------------------------------- structural score (pre-registered)
def structure(fl, ql, base=None, tol=0.5):
    """Score of a network by what was done to it, not by accuracy (see depthwise/SCORE.md).
    Error sums use the network's own scales: e = q - w / scale.
      dw_kernels_balanced: fraction of live depthwise 3x3 kernels with |sum e| <= 1/2
      pw_rows_balanced:    fraction of live pointwise rows with |sum e| <= 1/2
      stem_kernels_balanced, fc_rows_balanced: the same for the stem 3x3 kernels and the fc rows
      edits (vs base): changed codes, scales and biases per layer type."""
    out = {}
    for tag, names, unit in (("dw_kernels_balanced", DW, "row"), ("pw_rows_balanced", PW, "row"),
                             ("stem_kernels_balanced", ("stem",), "kernel"), ("fc_rows_balanced", ("fc",), "row")):
        ok, tot = 0, 0
        for n in names:
            e = ql[n]["q"] - u_of(fl, ql, n)
            live = live_rows(fl, n)
            E = np.abs(rows(e).sum(1))[live] if unit == "row" else np.abs(e.sum((2, 3)))[live].ravel()
            ok, tot = ok + int((E <= tol).sum()), tot + E.size
        out[tag] = round(ok / tot, 4)
    if base is not None:
        ed = {}
        for kind, names in (("stem", ("stem",)), ("dw", DW), ("pw", PW), ("fc", ("fc",))):
            ed[kind] = {"codes": int(sum((ql[n]["q"] != base[n]["q"]).sum() for n in names)),
                        "scales": int(sum((~np.isclose(ql[n]["scale"], base[n]["scale"], rtol=1e-6)).sum() for n in names)),
                        "biases": int(sum((~np.isclose(ql[n]["bias"], base[n]["bias"], rtol=1e-6, atol=1e-6)).sum()
                                          for n in names))}
        out["edits"] = ed
    return out


# --------------------------------------------------------------------------- BN statistics: BC, CLE, DFQ
def bn_stats():
    return {n: (SD[f"bn_{n}.bias"].astype(np.float64), np.abs(SD[f"bn_{n}.weight"].astype(np.float64))) for n in CONV}


def relu_mean(m, s):
    s = np.maximum(s, 1e-12)
    return m * norm.cdf(m / s) + s * norm.pdf(m / s)


def bn_input_means(stats):
    """Mean of each input channel of every layer, from BN statistics only (the image is normalized: mean 0)."""
    mu = {"stem": np.zeros(3)}
    for prev, n in zip(LAYERS[:-1], LAYERS[1:]):
        mu[n] = relu_mean(*stats[prev])
    return mu


def bias_correct(ql, fl, mu):
    out = copy.deepcopy(ql)
    for n in ql:
        dw = ql[n]["q"] * ql[n]["scale"].reshape(bshape(ql[n]["q"])) - fl[n]["weight"]
        if n in DW:
            shift = rows(dw).sum(1) * mu[n]                      # channel o reads only input channel o
        else:
            shift = (dw.sum((2, 3)) if dw.ndim == 4 else dw) @ mu[n]
        out[n]["bias"] = ql[n]["bias"] - shift
    return out


def cross_layer_equalize(fl, stats, iters=20):
    """DFQ equalization along stem-dw1-pw1-dw2-pw2-dw3-pw3-fc (ReLU and max-pooling commute with positive scaling).
    Channel c of layer a is divided by s_c, the input c of layer b multiplied by s_c; for depthwise b that is row c."""
    fl = copy.deepcopy(fl)
    stats = {k: (m.copy(), s.copy()) for k, (m, s) in stats.items()}
    for _ in range(iters):
        for a, b in zip(LAYERS[:-1], LAYERS[1:]):
            wa, wb = fl[a]["weight"], fl[b]["weight"]
            r1 = np.abs(rows(wa)).max(1)
            if b in DW:
                r2 = np.abs(rows(wb)).max(1)
            else:
                r2 = np.abs(wb).max(axis=(0, 2, 3)) if wb.ndim == 4 else np.abs(wb).max(0)
            live = (r1 > 1e-8) & (r2 > 1e-8)                            # dead channels keep s = 1
            s = np.where(live, np.sqrt(r1 * r2) / np.maximum(r2, 1e-12), 1.0)
            fl[a]["weight"] = wa / s.reshape(bshape(wa))
            fl[a]["bias"] = fl[a]["bias"] / s
            if b in DW:
                fl[b]["weight"] = wb * s.reshape(bshape(wb))
            else:
                fl[b]["weight"] = wb * (s.reshape(1, -1, 1, 1) if wb.ndim == 4 else s[None])
            m, sd = stats[a]
            stats[a] = (m / s, sd / s)
    return fl, stats


# ------------------------------------------------------------------------------------------- statistics
def boot_ci(correct, n_boot=2000, seed=1):
    rng = np.random.default_rng(seed)
    accs = correct[rng.integers(0, len(correct), size=(n_boot, len(correct)))].mean(1) * 100
    return [round(float(np.percentile(accs, 2.5)), 2), round(float(np.percentile(accs, 97.5)), 2)]


def paired(ca, cb, n_boot=2000, seed=2):
    rng = np.random.default_rng(seed)
    d = ca.astype(np.int8) - cb.astype(np.int8)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(1) * 100
    b, c = int((d == 1).sum()), int((d == -1).sum())
    n, k = b + c, min(b, c)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return {"diff_pp": round(float(d.mean() * 100), 2),
            "ci95": [round(float(np.percentile(boots, 2.5)), 2), round(float(np.percentile(boots, 97.5)), 2)],
            "mcnemar_p": float(f"{p:.3g}")}


# ------------------------------------------------------------------------------------------ error split
@torch.no_grad()
def error_split(fl, nets, n_img=256):
    """Per layer and network: E[term^2] / Var(z), averaged over outputs, on n_img validation images."""
    _, ins = forward(to_torch(fl), XV[:n_img], keep=True)
    res = {}
    for n in LAYERS:
        x = ins[n]
        w = torch.tensor(fl[n]["weight"], device=DEV)
        if n == "fc":
            P, kind = x.double(), "row"                                          # (samples, C)
        elif n in PW:
            P, kind = x.permute(0, 2, 3, 1).reshape(-1, x.shape[1]).double(), "row"
        else:                                                                    # 3x3 patches, (samples, C, 9)
            P = F.unfold(x, 3, padding=1).reshape(x.shape[0], x.shape[1], 9, -1).permute(0, 3, 1, 2)
            P, kind = P.reshape(-1, x.shape[1], 9).double(), "kernel"
        if kind == "row":
            z_ = P @ rows(w).T
        elif n in DW:
            z_ = (P * w.reshape(-1, 9)[None]).sum(2)
        else:
            z_ = P.reshape(len(P), -1) @ rows(w).T
        var = z_.var(0)
        live = var > 1e-10                                                       # skip dead channels
        var = var.clamp_min(1e-12)
        mu = P.mean(0)
        out = {"group": "row (all input channels)" if kind == "row" else "3x3 kernel", "live_outputs": int(live.sum())}
        for tag, ql in nets.items():
            s = torch.tensor(ql[n]["scale"], device=DEV)
            e = torch.tensor(ql[n]["q"], device=DEV, dtype=torch.float64) - w / s.reshape(bshape(w))
            if kind == "row":
                e = rows(e)                                                       # (O, C)
                xbar = P.mean(1, keepdim=True)
                t1 = xbar * (s * e.sum(1))[None]
                t2 = (P - xbar) @ (e * s[:, None]).T
                tmu = (mu @ (e * s[:, None]).T)[None]
            elif n in DW:
                e = e.reshape(-1, 9)                                              # (C, 9)
                xbar = P.mean(2)
                t1 = xbar * (s * e.sum(1))[None]
                t2 = ((P - xbar[..., None]) * e[None]).sum(2) * s[None]
                tmu = ((mu * e).sum(1) * s)[None]
            else:                                                                 # stem: O x C x 9
                e = e.reshape(e.shape[0], -1, 9)
                xbar = P.mean(2)
                t1 = (xbar @ e.sum(2).T) * s[None]
                t2 = (P - xbar[..., None]).reshape(len(P), -1) @ e.reshape(len(e), -1).T * s[None]
                tmu = ((mu.reshape(-1) @ e.reshape(len(e), -1).T) * s)[None]
            dy = t1 + t2
            rel = lambda a: float(((a ** 2).mean(0) / var)[live].mean())         # noqa: E731
            out[tag] = {"total": rel(dy), "group_mean_term": rel(t1), "detail_term": rel(t2),
                        "constant_mean_shift": rel(tmu.expand_as(dy))}
        res[n] = out
        print(n, {t: {k: round(v, 4) for k, v in out[t].items()} for t in nets}, flush=True)
    return res


def main():
    FL = fold()
    stats = bn_stats()
    mu = bn_input_means(stats)
    Q0 = quantize_at(FL, rtn_scales(FL))
    res = {"weights": {n: int(FL[n]["weight"].size) for n in LAYERS},
           "dead_rows": {n: int((~live_rows(FL, n)).sum()) for n in LAYERS},
           "live_weights": int(sum(np.count_nonzero(FL[n]["weight"]) for n in LAYERS)), "methods": {}, "only_one_type": {},
           "paired": {}}
    correct = {}

    def run(key, L, note, store=res["methods"]):
        pt = predict(L, XT).cpu().numpy()
        pv = predict(L, XV).cpu().numpy()
        ok = pt == YT_NP
        correct[key] = ok
        store[key] = {"val": round(100 * float((pv == D["val"][1]).mean()), 2), "test": round(100 * float(ok.mean()), 2),
                      "test_ci95": boot_ci(ok), "note": note}
        print(f"{key:24s} val {store[key]['val']:6.2f}  test {store[key]['test']:6.2f} {store[key]['test_ci95']}  {note}",
              flush=True)

    run("float", FL, "FP32, BN folded")
    run("rtn_tensor", deq(quantize_at(FL, per_tensor_scales(FL))), "per-tensor RTN")
    run("rtn", deq(Q0), "per-row RTN")
    q_mse = quantize_at(FL, mse_scales(FL))
    run("mse", deq(q_mse), "per-row MSE clipping")
    run("bc_bn", deq(bias_correct(Q0, FL, mu)), "RTN + BN bias correction")
    fl_cle, st_cle = cross_layer_equalize(FL, stats)
    q_cle = quantize_at(fl_cle, rtn_scales(fl_cle))
    run("cle", deq(q_cle), "CLE + RTN")
    run("dfq", deq(bias_correct(q_cle, fl_cle, bn_input_means(st_cle))), "DFQ: CLE + RTN + BN bias correction")
    q_kd = kernel_balance(FL, Q0, DW)
    q_rp = row_balance(FL, Q0, PW)
    q_both = row_balance(FL, q_kd, PW)
    q_all = row_balance(FL, kernel_balance(FL, q_both, ("stem",)), ("fc",))
    run("kb_dw", deq(q_kd), "kernel balancing, depthwise kernels only")
    run("rs_pw", deq(q_rp), "row-sum balancing, pointwise rows only")
    run("kb_dw_rs_pw", deq(q_both), "both")
    run("balance_all", deq(q_all), "both + stem kernels + fc rows")
    q_kb_pw = kernel_balance(FL, Q0, PW)
    res["kb_on_pw_changed_codes"] = int(sum((q_kb_pw[n]["q"] != Q0[n]["q"]).sum() for n in PW))
    run("kb_pw_noop", deq(q_kb_pw), f"kernel balancing on pointwise: {res['kb_on_pw_changed_codes']} codes change")
    run("kb_dw_rs_pw_bc", deq(bias_correct(q_both, FL, mu)), "both + BN bias correction")
    run("balance_all_bc", deq(bias_correct(q_all, FL, mu)), "all balancing + BN bias correction")
    q_mse_all = row_balance(FL, kernel_balance(FL, q_mse, ("stem",) + DW), PW + ("fc",))
    run("mse_balance_all_bc", deq(bias_correct(q_mse_all, FL, mu)), "MSE + all balancing + BN bias correction")
    q_bc = bias_correct(Q0, FL, mu)
    res["structure"] = {k: structure(FL, q, Q0) for k, q in (
        ("rtn", Q0), ("bc_bn", q_bc), ("kb_dw", q_kd), ("rs_pw", q_rp), ("kb_dw_rs_pw", q_both),
        ("balance_all", q_all), ("kb_dw_rs_pw_bc", bias_correct(q_both, FL, mu)))}
    for k, v in res["structure"].items():
        print("structure", k, v)
    for kind, names in (("stem", ("stem",)), ("dw", DW), ("pw", PW), ("fc", ("fc",))):
        mixed = {n: (deq(Q0)[n] if n in names else FL[n]) for n in LAYERS}
        run(f"rtn_only_{kind}", mixed, f"RTN on {kind} only, rest float", store=res["only_one_type"])
    for a, b in (("kb_dw_rs_pw", "dfq"), ("kb_dw_rs_pw", "bc_bn"), ("kb_dw", "dfq"), ("kb_dw", "rtn"),
                 ("rs_pw", "rtn"), ("rs_pw", "kb_dw"), ("dfq", "bc_bn"), ("cle", "rtn"), ("kb_dw_rs_pw_bc", "bc_bn"),
                 ("kb_dw_rs_pw_bc", "dfq")):
        res["paired"][f"{a}-{b}"] = paired(correct[a], correct[b])
        print("paired", a, b, res["paired"][f"{a}-{b}"])
    res["error_split"] = error_split(FL, {"rtn": Q0, "kb_dw": q_kd, "rs_pw": q_rp, "kb_dw_rs_pw": q_both})
    Path(ROOT / "results/dwsep_gate.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
