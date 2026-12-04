"""Distribution shift on the Hailo int4 network: CIFAR-10-C-style corruptions of the test set (severity 3 of
Hendrycks & Dietterich, re-implemented in numpy, no download), scored in the DFC emulator for the float network, the
compiler's levels 0-3, kernel balancing (with and without bias correction) and the Opus edit. Calibration (activation
ranges, and the data the compiler's levels 1-3 fit to) stays on clean training images, as in deployment.

WSL:  python hailo/shift.py   -> results/hailo_shift.json  (about 30 min on CPU)
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from edits import apply_edits, bias_correct, chunk_blocks, kernel_balance, paired  # noqa: E402
from har_lib import LAYERS, ROOT, W, Har, data, k  # noqa: E402
from hailo_sdk_client import InferenceContext  # noqa: E402

MEAN = np.array([0.4914, 0.4822, 0.4465], np.float32)
STD = np.array([0.2470, 0.2435, 0.2616], np.float32)
RUN = "runs/p2hailo_opus-5-5_high"


def _pil(x, f):
    out = np.empty_like(x)
    for i, im in enumerate(x):
        out[i] = np.asarray(f(Image.fromarray(np.uint8(np.rint(im * 255)))), np.float32) / 255
    return out


def _jpeg(im, q=58):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=q)
    return Image.open(buf).convert("RGB")


# severity 3 parameters of CIFAR-10-C; images in [0, 1], NHWC
CORRUPTIONS = {
    "gaussian_noise": lambda x, r: x + r.normal(0, 0.08, x.shape),
    "gaussian_blur": lambda x, r: np.stack([gaussian_filter(im, (0.7, 0.7, 0)) for im in x]),
    "contrast": lambda x, r: (x - x.mean((1, 2, 3), keepdims=True)) * 0.4 + x.mean((1, 2, 3), keepdims=True),
    "brightness": lambda x, r: x + 0.15,
    "jpeg": lambda x, r: _pil(x, _jpeg),
    "pixelate": lambda x, r: _pil(x, lambda im: im.resize((27, 27), Image.BOX).resize((32, 32), Image.BOX)),
}


def corrupt(xn, name, seed=0):
    x = np.clip(xn * STD + MEAN, 0, 1)
    x = np.clip(CORRUPTIONS[name](x, np.random.default_rng(seed)), 0, 1).astype(np.float32)
    return ((x - MEAN) / STD).astype(np.float32)


def main():
    xt, yt = data("test")
    n = int(sys.argv[1]) if len(sys.argv) > 1 else len(yt)  # a smaller n is only for smoke tests
    xt, yt = xt[:n], yt[:n]
    h = Har()
    codes0 = {L: h.codes(L) for L in LAYERS}
    bias0 = {L: h.p0[k(L, "bias")].copy() for L in LAYERS}
    kb = kernel_balance(h, codes0)
    blocks = chunk_blocks((Path(ROOT) / RUN / "reply.txt").read_text(encoding="utf-8", errors="replace"))
    oc, ob, _ = apply_edits(codes0, bias0, {L: h.qrange(L) for L in LAYERS},
                            [ln for i in sorted(blocks) for ln in blocks[i]])
    # (har, params, emulator context)
    methods = {
        "float": (h, h.p0, InferenceContext.SDK_NATIVE),
        "hailo_o0": (h, h.with_codes(codes0, bias0), InferenceContext.SDK_QUANTIZED),
        "kernel_balance": (h, h.with_codes(kb, bias0), InferenceContext.SDK_QUANTIZED),
        "kernel_balance_bias_corr": (h, h.with_codes(kb, bias_correct(h, kb, bias0)), InferenceContext.SDK_QUANTIZED),
        "opus": (h, h.with_codes(oc, ob), InferenceContext.SDK_QUANTIZED),
    }
    for o in (1, 2, 3):
        h2 = Har(f"{W}/smallcnn_hailo10h_w4_o{o}.har")
        methods[f"hailo_o{o}"] = (h2, h2.p0, InferenceContext.SDK_QUANTIZED)

    sets = {"clean": xt, **{c: corrupt(xt, c) for c in CORRUPTIONS}}
    ok = {m: {} for m in methods}
    res = {"severity": 3, "methods": {m: {} for m in methods}}
    for s, x in sets.items():
        for m, (har, p, ctx) in methods.items():
            pred = har.logits(p, x, ctx).argmax(1)
            ok[m][s] = pred == yt
            res["methods"][m][s] = round(100 * float(ok[m][s].mean()), 2)
            print(s, m, res["methods"][m][s], flush=True)
    shifted = [s for s in sets if s != "clean"]
    for m in methods:
        r = res["methods"][m]
        r["mean_shifted"] = round(float(np.mean([r[s] for s in shifted])), 2)
        r["drop_vs_clean"] = round(r["clean"] - r["mean_shifted"], 2)
        allok = np.concatenate([ok[m][s] for s in shifted])
        r["vs_opus_pooled"] = paired(allok, np.concatenate([ok["opus"][s] for s in shifted]))
        r["vs_kernel_balance_pooled"] = paired(allok, np.concatenate([ok["kernel_balance"][s] for s in shifted]))
        r["vs_opus_per_set"] = {s: paired(ok[m][s], ok["opus"][s])["diff_pp"] for s in shifted}
    print(json.dumps({m: {kk: v for kk, v in r.items() if not kk.startswith("vs_")} for m, r in res["methods"].items()},
                     indent=1))
    if n == 10000:
        (Path(ROOT) / "results/hailo_shift.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
