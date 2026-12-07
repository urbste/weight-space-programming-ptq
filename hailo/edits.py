"""Edits, code-side methods and statistics for the Hailo HAR task (numpy only; used inside WSL with har_lib).

Layout (as in the HAR): conv kernel codes (kh, kw, cin, cout), fc codes (cin, cout); row = output channel.
"""
import re
from math import comb

import numpy as np

CONVS = ("conv1", "conv2", "conv3", "conv4")
NAME2LAYER = {"conv1": "conv1", "conv2": "conv2", "conv3": "conv3", "conv4": "conv4", "fc": "dense_conv5"}
STAT_SRC = {"conv1": "input_layer1", "conv2": "conv1", "conv3": "maxpool1", "conv4": "maxpool2", "dense_conv5": "avgpool1"}


def chunk_blocks(text):
    blocks = {}
    for m in re.finditer(r"^BEGIN CHUNK (\d+)\s*$(.*?)^END CHUNK \1\s*$", text, re.S | re.M):
        blocks[int(m.group(1))] = [l.strip() for l in m.group(2).splitlines()
                                   if l.strip() and not l.strip().startswith(("#", "```"))]
    return blocks


def apply_edits(codes, biases, ranges, lines):
    """Edit language of llm/hailo/int4/task.txt. Invalid lines are skipped and counted, never repaired."""
    codes = {k: v.copy() for k, v in codes.items()}
    biases = {k: v.copy() for k, v in biases.items()}
    st = {"lines": len(lines), "applied": 0, "invalid": [], "by_kind": {}}
    for ln in lines:
        t = ln.replace(",", " ").split()
        try:
            kind, name, row = t[0].upper(), t[1], int(t[2])
            if name not in NAME2LAYER:
                raise ValueError("unknown layer")
            L = NAME2LAYER[name]
            q = codes[L]
            lo, hi = ranges[L]
            nout = q.shape[-1]
            if not 0 <= row < nout:
                raise ValueError("row out of range")

            def code(s):
                v = int(s)
                if not lo <= v <= hi:
                    raise ValueError(f"code {v} out of range")
                return v

            if kind == "Q" and q.ndim == 4:
                if len(t) != 6: raise ValueError("arity")
                ic, pos = int(t[3]), int(t[4])
                if not (0 <= ic < q.shape[2] and 0 <= pos < 9): raise ValueError("index")
                q[pos // 3, pos % 3, ic, row] = code(t[5])
            elif kind == "Q":
                if len(t) != 5: raise ValueError("arity")
                i = int(t[3])
                if not 0 <= i < q.shape[0]: raise ValueError("index")
                q[i, row] = code(t[4])
            elif kind == "K" and q.ndim == 4:
                ic = int(t[3])
                if len(t) != 13 or not 0 <= ic < q.shape[2]: raise ValueError("arity/index")
                q[:, :, ic, row] = np.array([code(x) for x in t[4:13]]).reshape(3, 3)
            elif kind == "R" and q.ndim == 2:
                if len(t) != 3 + q.shape[0]: raise ValueError("arity")
                q[:, row] = [code(x) for x in t[3:]]
            elif kind == "B":
                if len(t) != 4: raise ValueError("arity")
                biases[L][row] = float(t[3])
            else:
                raise ValueError("unknown kind")
            st["applied"] += 1
            st["by_kind"][kind] = st["by_kind"].get(kind, 0) + 1
        except (ValueError, IndexError) as ex:
            st["invalid"].append(f"{ln[:80]}  <- {ex}")
    return codes, biases, st


def balance_groups(u, q, lo, hi, tol=0.5):
    """Per group (row of u/q): re-round the weights closest to their boundary, in the direction that reduces the
    error sum, until |sum(q - u)| <= tol (the rule of llm/reference_methods.py, with the chip's code range)."""
    q2 = q.copy()
    for g in range(len(u)):
        while True:
            e = q2[g] - u[g]
            d = e.sum()
            if abs(d) <= tol:
                break
            s = -np.sign(d)
            cand = q2[g] + s
            cost = np.abs(cand - u[g]) - np.abs(e)
            cost[(cand < lo) | (cand > hi)] = np.inf
            j = int(np.argmin(cost))
            if not np.isfinite(cost[j]) or abs(d + s) >= abs(d):
                break
            q2[g, j] = cand[j]
    return q2


def kernels(a):
    """(kh, kw, cin, cout) -> (cin*cout, 9) with pos = 3*kh + kw."""
    kh, kw, ci, co = a.shape
    return a.reshape(kh * kw, ci * co).T


def unkernels(g, shape):
    kh, kw, ci, co = shape
    return g.T.reshape(kh, kw, ci, co)


def kernel_balance(h, codes):
    out = dict(codes)
    for L in CONVS:
        lo, hi = h.qrange(L)
        out[L] = unkernels(balance_groups(kernels(h.u(L)), kernels(codes[L]), lo, hi), codes[L].shape)
    return out


def bias_correct(h, codes, biases, layers=CONVS + ("dense_conv5",)):
    """Shift each bias against the mean output error of its row, from the input-activation means the HAR stores
    (calibration statistics; withheld from the LLM). Zero padding at the borders is ignored."""
    out = dict(biases)
    for L in layers:
        mean = h.p0[f"smallcnn/{STAT_SRC[L]}/stats/output_0/mean:0"].astype(np.float64)
        e = (codes[L] - h.u(L)) * h.step(L)  # weight error in float units
        if e.ndim == 4:
            e = e.sum((0, 1))
        out[L] = (biases[L] - mean @ e).astype(np.float32)
    return out


def structure(h, codes):
    """Pre-registered structural score (hailo/SCORE.md): fraction of conv 3x3 kernels with |sum(q - u)| <= 1/2."""
    res, tot, bal = {}, 0, 0
    for L in CONVS:
        s = np.abs(kernels(codes[L] - h.u(L)).sum(1))
        res[L] = round(float((s <= 0.5).mean()), 4)
        tot, bal = tot + len(s), bal + int((s <= 0.5).sum())
    res["all_conv"] = round(bal / tot, 4)
    return res


def changed(h, codes, biases):
    c = {L: int((codes[L] != h.codes(L)).sum()) for L in codes}
    b = {L: int((~np.isclose(biases[L], h.p0[f"smallcnn/{L}/bias:0"])).sum()) for L in biases}
    return {"codes": c, "biases": b}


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
