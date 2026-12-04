"""Score an LLM reply on the Hailo HAR task (hailo/SCORE.md): apply the edit lines to the level-0 HAR, run the edited
integer network in the DFC emulator, compute the structural score and the pre-registered outcome, and save the edited
HAR so it can be compiled or inspected.

WSL:  python hailo/eval_har.py runs/p2hailo_opus-5-5_high
  -> <run>/score.json, <run>/edited.har, results/hailo_llm.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edits import (CONVS, apply_edits, bias_correct, boot_ci, changed, chunk_blocks, kernel_balance,  # noqa: E402
                   paired, structure)
from har_lib import LAYERS, ROOT, W, Har, data, k  # noqa: E402
from hailo_sdk_client import InferenceContext  # noqa: E402


def outcome(struct, vs0):
    sig = vs0["diff_pp"] > 0 and vs0["mcnemar_p"] < 0.01
    if not sig:
        return "C. no repair"
    return "A. repaired with the rule" if struct["all_conv"] >= 0.90 else "B. repaired by other means"


def main(run):
    run = Path(ROOT) / run
    h = Har()
    xt, yt = data("test")
    xv, yv = data("val")
    codes0 = {L: h.codes(L) for L in LAYERS}
    bias0 = {L: h.p0[k(L, "bias")].copy() for L in LAYERS}
    ranges = {L: h.qrange(L) for L in LAYERS}
    blocks = chunk_blocks((run / "reply.txt").read_text(encoding="utf-8", errors="replace"))
    codes, biases, st = apply_edits(codes0, bias0, ranges, [ln for i in sorted(blocks) for ln in blocks[i]])
    p = h.with_codes(codes, biases)
    acc, pred = h.accuracy(p, xt, yt)
    accv, _ = h.accuracy(p, xv, yv)
    acc_be, _ = h.accuracy(p, xt, yt, InferenceContext.SDK_BIT_EXACT)
    ok = pred == yt
    ref = {m: np.load(f"{W}/pred_{m}.npy") == yt for m in
           ("hailo_o0", "kernel_balance", "kernel_balance_bias_corr", "hailo_o1", "hailo_o2", "hailo_o3")}
    s = structure(h, codes)
    vs = {m: paired(ok, c) for m, c in ref.items()}

    # post-hoc diagnostics (not part of the pre-registered score)
    diag = {}
    diag["codes_only"] = h.accuracy(h.with_codes(codes, bias0), xt, yt)[0]
    diag["biases_only"] = h.accuracy(h.with_codes(codes0, biases), xt, yt)[0]
    diag["plus_bias_corr_har_stats"] = h.accuracy(h.with_codes(codes, bias_correct(h, codes, biases)), xt, yt)[0]
    diag["kernel_balance_of_its_codes"] = h.accuracy(h.with_codes(kernel_balance(h, codes), biases), xt, yt)[0]
    for L in LAYERS:  # revert one layer at a time
        c2, b2 = dict(codes), dict(biases)
        c2[L], b2[L] = codes0[L], bias0[L]
        diag[f"revert_{L}"] = h.accuracy(h.with_codes(c2, b2), xt, yt)[0]
    e = {L: (codes[L] - h.u(L)) for L in CONVS}
    diag["median_abs_kernel_error_sum"] = {L: round(float(np.median(np.abs(e[L].sum((0, 1))))), 3) for L in CONVS}
    diag["mean_abs_weight_error"] = {L: round(float(np.abs(e[L]).mean()), 4) for L in CONVS}
    diag["max_code_shift"] = {L: int(np.abs(codes[L] - codes0[L]).max()) for L in LAYERS}

    res = {"run": run.name, "chunks_answered": sorted(blocks),
           "edit_stats": {**st, "invalid": st["invalid"][:50], "n_invalid": len(st["invalid"])},
           "changed": changed(h, codes, biases), "structure": s, "outcome": outcome(s, vs["hailo_o0"]),
           "test": acc, "test_ci95": boot_ci(ok), "val": accv, "test_bit_exact": acc_be, "vs": vs,
           "post_hoc": diag}
    print(json.dumps(res, indent=1))
    (run / "score.json").write_text(json.dumps(res, indent=1))
    allp = Path(ROOT) / "results/hailo_llm.json"
    allr = json.loads(allp.read_text()) if allp.exists() else {}
    allr[run.name] = res
    allp.write_text(json.dumps(allr, indent=1))
    # the edited archive itself
    h.save(p, run / "edited.har")


if __name__ == "__main__":
    main(sys.argv[1])
