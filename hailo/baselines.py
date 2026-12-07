"""Reference methods on the Hailo int4 network, all scored in the DFC emulator (SDK_QUANTIZED; BIT_EXACT for the
code-side ones as a check). Code-side methods keep the compiler's steps (the grid the LLM edits) and change only codes
and biases; the compiler's own optimization levels 1-3 re-run its quantization with calibration data.

WSL:  python hailo/baselines.py   -> results/hailo_baselines.json, hailo/work/pred_<method>.npy
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edits import bias_correct, boot_ci, changed, kernel_balance, paired, structure  # noqa: E402
from har_lib import LAYERS, ROOT, W, Har, data, k  # noqa: E402
from hailo_sdk_client import InferenceContext  # noqa: E402


def main():
    h = Har()
    xt, yt = data("test")
    xv, yv = data("val")
    codes0 = {L: h.codes(L) for L in LAYERS}
    bias0 = {L: h.p0[k(L, "bias")].copy() for L in LAYERS}
    kb = kernel_balance(h, codes0)
    methods = {
        "hailo_o0": (codes0, bias0, "none"),
        "kernel_balance": (kb, bias0, "none"),
        "bias_corr_har_stats": (codes0, bias_correct(h, codes0, bias0), "HAR calib. stats"),
        "kernel_balance_bias_corr": (kb, bias_correct(h, kb, bias0), "HAR calib. stats"),
    }
    res = {"float_native": {"test": h.accuracy(h.p0, xt, yt, InferenceContext.SDK_NATIVE)[0]}, "methods": {}}
    preds = {}
    for name, (c, b, dat) in methods.items():
        p = h.with_codes(c, b)
        acc, pred = h.accuracy(p, xt, yt)
        accv, _ = h.accuracy(p, xv, yv)
        acc_be, _ = h.accuracy(p, xt, yt, InferenceContext.SDK_BIT_EXACT)
        np.save(f"{W}/pred_{name}.npy", pred)
        preds[name] = pred == yt
        res["methods"][name] = {"data": dat, "test": acc, "test_ci95": boot_ci(preds[name]), "val": accv,
                                "test_bit_exact": acc_be, "structure": structure(h, c), "changed": changed(h, c, b)}
        print(name, res["methods"][name], flush=True)
    for name in ("kernel_balance", "bias_corr_har_stats", "kernel_balance_bias_corr"):
        res["methods"][name]["vs_hailo_o0"] = paired(preds[name], preds["hailo_o0"])
    res["methods"]["kernel_balance_bias_corr"]["vs_kernel_balance"] = paired(preds["kernel_balance_bias_corr"],
                                                                             preds["kernel_balance"])
    for o, what in ((1, "bias correction, 64 calib. images"), (2, "quantization-aware fine-tuning, 1,024 images"),
                    (3, "AdaRound, 1,024 images")):
        r = json.loads(Path(f"{ROOT}/results/hailo_hailo10h_w4_o{o}.json").read_text())
        h2 = Har(f"{W}/smallcnn_hailo10h_w4_o{o}.har")
        acc, pred = h2.accuracy(h2.p0, xt, yt)
        np.save(f"{W}/pred_hailo_o{o}.npy", pred)
        res["methods"][f"hailo_o{o}"] = {"data": what, "test": acc, "test_ci95": boot_ci(pred == yt),
                                         "val": r["quantized_val"], "weight_bits": {L: h2.bits(L) for L in LAYERS},
                                         "vs_hailo_o0": paired(pred == yt, preds["hailo_o0"]),
                                         "vs_kernel_balance": paired(pred == yt, preds["kernel_balance"])}
        print(f"hailo_o{o}", res["methods"][f"hailo_o{o}"], flush=True)
    Path(f"{ROOT}/results/hailo_baselines.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
