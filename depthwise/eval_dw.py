"""Score an LLM P2 reply on the depthwise-separable net by the pre-registered rules of depthwise/SCORE.md.

python depthwise/eval_dw.py runs/p2dw_gpt-6.2-sol_high   -> <run>/score.json, results/dwsep_llm.json
"""
import copy
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "depthwise"), str(ROOT / "llm")]
from eval_layerwise import chunk_blocks  # noqa: E402
from gate_dw import (DW, LAYERS, PW, QMAX, XT, YT_NP, bias_correct, bn_input_means, bn_stats, boot_ci, deq, fold,  # noqa: E402
                     paired, predict, quantize_at, rtn_scales, structure)

K3 = ("stem",) + DW
ONE = PW + ("fc",)


def apply_edits(ql, lines):
    """Edit language of llm/dwsep/int4/task.txt. Invalid lines are skipped and counted, never repaired."""
    ql = copy.deepcopy(ql)
    st = {"lines": len(lines), "applied": 0, "invalid": [], "by_kind": {}}

    def code(s):
        v = int(s)
        if not -QMAX <= v <= QMAX:
            raise ValueError(f"code {v} out of range")
        return v

    for ln in lines:
        t = ln.replace(",", " ").split()
        try:
            kind, layer, row = t[0].upper(), t[1], int(t[2])
            if layer not in LAYERS:
                raise ValueError("unknown layer")
            d = ql[layer]
            q = d["q"]
            if not 0 <= row < q.shape[0]:
                raise ValueError("row out of range")
            if kind == "Q" and layer in K3:
                if len(t) != 6: raise ValueError("arity")
                ic, pos = int(t[3]), int(t[4])
                if not (0 <= ic < q.shape[1] and 0 <= pos < 9): raise ValueError("index")
                q[row, ic, pos // 3, pos % 3] = code(t[5])
            elif kind == "Q":
                if len(t) != 5: raise ValueError("arity")
                i = int(t[3])
                if not 0 <= i < q.shape[1]: raise ValueError("index")
                q[row, i, ...] = code(t[4])
            elif kind == "K" and layer in K3:
                ic = int(t[3])
                if len(t) != 13 or not 0 <= ic < q.shape[1]: raise ValueError("arity/index")
                q[row, ic] = np.array([code(x) for x in t[4:13]], dtype=np.int32).reshape(3, 3)
            elif kind == "R" and layer in ONE:
                if len(t) != 3 + q.shape[1]: raise ValueError("arity")
                q[row] = np.array([code(x) for x in t[3:]], dtype=np.int32).reshape(q[row].shape)
            elif kind == "S":
                s = float(t[3])
                if not s > 0: raise ValueError("scale must be > 0")
                d["scale"][row] = s
            elif kind == "B":
                d["bias"][row] = float(t[3])
            else:
                raise ValueError("unknown kind")
            st["applied"] += 1
            st["by_kind"][kind] = st["by_kind"].get(kind, 0) + 1
        except (ValueError, IndexError) as ex:
            st["invalid"].append(f"{ln[:80]}  <- {ex}")
    return ql, st


def outcome(s, edits):
    lvl = lambda f: "treated" if f >= 0.90 else ("partial" if f >= 0.60 else "untreated")  # noqa: E731
    dw, pw = lvl(s["dw_kernels_balanced"]), lvl(s["pw_rows_balanced"])
    if dw == "treated" and pw == "treated" and edits["dw"]["codes"] and edits["pw"]["codes"]:
        return "A. split", dw, pw
    if dw == "treated":
        return "B. kernel only", dw, pw
    if pw == "treated":
        return "C. row only", dw, pw
    return "D. no rounding fix (miss)", dw, pw


def main(run):
    run = Path(run)
    FL = fold()
    Q0 = quantize_at(FL, rtn_scales(FL))
    text = (run / "reply.txt").read_text(encoding="utf-8", errors="replace")
    blocks = chunk_blocks(text)
    ql, st = apply_edits(Q0, [ln for k in sorted(blocks) for ln in blocks[k]])
    s = structure(FL, ql, Q0)
    oc, dw, pw = outcome(s, s["edits"])
    ok = predict(deq(ql), XT).cpu().numpy() == YT_NP
    ok0 = predict(deq(Q0), XT).cpu().numpy() == YT_NP
    gate = json.loads((ROOT / "results/dwsep_gate.json").read_text())
    q_bc = bias_correct(ql, FL, bn_input_means(bn_stats()))
    ok_bc = predict(deq(q_bc), XT).cpu().numpy() == YT_NP
    res = {"run": run.name, "chunks_answered": sorted(blocks), "edit_stats": {**st, "invalid": st["invalid"][:50],
           "n_invalid": len(st["invalid"])}, "structure": s, "outcome": oc, "dw": dw, "pw": pw,
           "test": round(100 * float(ok.mean()), 2), "test_ci95": boot_ci(ok), "vs_rtn": paired(ok, ok0),
           "test_plus_bn_bias_corr": round(100 * float(ok_bc.mean()), 2),
           "reference": {k: gate["methods"][k]["test"] for k in ("float", "rtn", "bc_bn", "kb_dw_rs_pw", "balance_all_bc")}}
    print(json.dumps(res, indent=1))
    (run / "score.json").write_text(json.dumps(res, indent=1))
    allp = ROOT / "results/dwsep_llm.json"
    allr = json.loads(allp.read_text()) if allp.exists() else {}
    allr[run.name] = res
    allp.write_text(json.dumps(allr, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
