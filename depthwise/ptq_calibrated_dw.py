"""Calibrated ceiling for the depthwise-separable net: AdaRound and GPTQ, exactly as analysis/ptq_calibrated.py
does for SmallCNN (1,024 calibration images from the 45k training split, RTN per-row max scales, only the rounding
is optimized, sequential layer-by-layer reconstruction of each layer's float pre-activation output).

python depthwise/ptq_calibrated_dw.py   -> results/dwsep_calibrated.json  (GPU, a few minutes)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "depthwise")]
from data import load_raw, normalize  # noqa: E402
from gate_dw import (DEV, DW, LAYERS, POOL_AFTER, QMAX, XT, YT_NP, boot_ci, deq, fold, predict, quantize_at,  # noqa: E402
                     rtn_scales, structure)

N_CALIB = 1024
FL = fold()
Q0 = quantize_at(FL, rtn_scales(FL))
val_idx = np.load(ROOT / "exports/val_idx.npy")
(x_tr, _), _ = load_raw(str(ROOT / "data"))
train_idx = np.setdiff1d(np.arange(50000), val_idx)
calib = torch.tensor(normalize(x_tr[np.random.default_rng(0).choice(train_idx, N_CALIB, replace=False)]), device=DEV)


def T(a):
    return torch.tensor(np.asarray(a), dtype=torch.float32, device=DEV)


def op(n, x, w, b):
    if n == "fc":
        return x @ w.T + b
    return F.conv2d(x, w, b, padding=w.shape[-1] // 2, groups=w.shape[0] if n in DW else 1)


def post(n, y):
    if n == "fc":
        return y
    y = F.relu(y)
    if n in POOL_AFTER:
        y = F.max_pool2d(y, 2)
    if n == "pw3":
        y = y.mean((2, 3))
    return y


@torch.no_grad()
def float_targets():
    x, out = calib, {}
    for n in LAYERS:
        out[n] = op(n, x, T(FL[n]["weight"]), T(FL[n]["bias"]))
        x = post(n, out[n])
    return out


def adaround_layer(n, x_in, y_t, w, s, b, iters=10000, lam=0.01, bs=64, lr=1e-3):
    shp = (-1,) + (1,) * (w.dim() - 1)
    u = w / s.view(shp)
    fl_u = torch.floor(u)
    rest = (u - fl_u).clamp(1e-4, 1 - 1e-4)
    zeta, gamma = 1.1, -0.1
    V = (-torch.log((zeta - gamma) / (rest - gamma) - 1)).clone().requires_grad_(True)
    opt = torch.optim.Adam([V], lr=lr)

    def h():
        return torch.clamp(torch.sigmoid(V) * (zeta - gamma) + gamma, 0, 1)

    warm = int(0.2 * iters)
    for it in range(iters):
        idx = torch.randint(0, len(x_in), (bs,), device=DEV)
        wq = s.view(shp) * torch.clamp(fl_u + h(), -QMAX, QMAX)
        rec = F.mse_loss(op(n, x_in[idx], wq, b), y_t[idx])
        reg = torch.zeros((), device=DEV)
        if it >= warm:
            beta = 20 + (2 - 20) * (it - warm) / (iters - warm)
            reg = (1 - (2 * h() - 1).abs().pow(beta)).sum()
        loss = rec + lam * reg
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return torch.clamp(fl_u + (h() >= 0.5).float(), -QMAX, QMAX)


@torch.no_grad()
def gptq_rows(X, W, sc, damp=0.01):
    """GPTQ for one weight matrix W (rows x inputs) with inputs X (samples x inputs)."""
    W = W.clone()
    H = 2 * X.T.double() @ X.double() / len(X)
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += damp * torch.mean(torch.diag(H)) * torch.eye(len(H), device=DEV, dtype=H.dtype)
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True).float()
    Q = torch.zeros_like(W)
    for j in range(W.shape[1]):
        wj = W[:, j]
        qj = torch.clamp(torch.round(wj / sc), -QMAX, QMAX)
        Q[:, j] = qj
        err = (wj - qj * sc) / Hinv[j, j]
        W[:, j:] -= err[:, None] * Hinv[j, j:][None, :]
    return Q


@torch.no_grad()
def gptq_layer(n, x_in, w, s):
    if n == "fc":
        return gptq_rows(x_in, w, s)
    if n in DW:  # every depthwise row reads one input channel: one 9-input GPTQ problem per channel
        P = F.unfold(x_in, 3, padding=1).reshape(len(x_in), w.shape[0], 9, -1)
        Q = torch.zeros_like(w).reshape(w.shape[0], 9)
        for c in range(w.shape[0]):
            Xc = P[:, c].transpose(1, 2).reshape(-1, 9)
            Q[c] = gptq_rows(Xc, w[c].reshape(1, 9), s[c:c + 1])[0]
        return Q.reshape(w.shape)
    k = w.shape[-1]
    X = (F.unfold(x_in, k, padding=k // 2).transpose(1, 2).reshape(-1, w.shape[1] * k * k) if k == 3
         else x_in.permute(0, 2, 3, 1).reshape(-1, w.shape[1]))
    return gptq_rows(X, w.reshape(w.shape[0], -1), s).reshape(w.shape)


def run(method):
    q = {n: dict(d) for n, d in Q0.items()}
    yt, x = float_targets(), calib
    for n in LAYERS:
        w, b, s = T(FL[n]["weight"]), T(FL[n]["bias"]), T(Q0[n]["scale"])
        codes = adaround_layer(n, x, yt[n], w, s, b) if method == "adaround" else gptq_layer(n, x, w, s)
        q[n]["q"] = codes.cpu().numpy().astype(np.int32)
        with torch.no_grad():
            x = post(n, op(n, x, codes * s.view((-1,) + (1,) * (w.dim() - 1)), b))
        print(f"  {method} {n} done", flush=True)
    ok = predict(deq(q), XT).cpu().numpy() == YT_NP
    return {"test": round(100 * float(ok.mean()), 2), "test_ci95": boot_ci(ok),
            "codes_changed": int(sum((q[n]["q"] != Q0[n]["q"]).sum() for n in LAYERS)),
            "structure": structure(FL, q, Q0)}


def main():
    torch.manual_seed(0)
    out = {"n_calib": N_CALIB, "scales": "RTN per-row max"}
    for m in ("gptq", "adaround"):
        out[m] = run(m)
        print(m, out[m], flush=True)
    Path(ROOT / "results/dwsep_calibrated.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
