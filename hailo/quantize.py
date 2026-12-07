"""Quantize the parsed SmallCNN with the Hailo DFC and score it in the emulator (run in WSL, hailo55 venv, CPU).

python hailo/quantize.py <tag> <model script file (.alls)> [arch]
  -> hailo/work/smallcnn_<arch>_<tag>.har, results/hailo_<arch>_<tag>.json
Accuracy: SDK_NATIVE (float, BN folded by the parser) and SDK_QUANTIZED (the emulated integer network) on the 10k test
images, and SDK_QUANTIZED on the 5k val split.
"""
import json
import sys

import numpy as np
from hailo_sdk_client import ClientRunner, InferenceContext

ROOT = "/mnt/c/Users/rayen/Desktop/weight-space-programming-ptq"
W = f"{ROOT}/hailo/work"
tag, script = sys.argv[1], sys.argv[2]  # model script file path (the DFC also accepts the text)
arch = sys.argv[3] if len(sys.argv) > 3 else "hailo10h"


def acc(runner, ctx_kind, x, y):
    with runner.infer_context(ctx_kind) as ctx:
        out = runner.infer(ctx, x, batch_size=500)
    return round(100 * float((np.asarray(out).reshape(len(x), -1).argmax(1) == y).mean()), 2)


def main():
    r = ClientRunner(har=f"{W}/smallcnn_{arch}_parsed.har", hw_arch=arch)
    r.load_model_script(script)
    r.optimize(np.load(f"{W}/calib.npy"))
    r.save_har(f"{W}/smallcnn_{arch}_{tag}.har")
    xt, yt = np.load(f"{W}/test.npy"), np.load(f"{W}/test_y.npy")
    xv, yv = np.load(f"{W}/val.npy"), np.load(f"{W}/val_y.npy")
    res = {"arch": arch, "tag": tag, "model_script": script,
           "native_test": acc(r, InferenceContext.SDK_NATIVE, xt, yt),
           "quantized_test": acc(r, InferenceContext.SDK_QUANTIZED, xt, yt),
           "quantized_val": acc(r, InferenceContext.SDK_QUANTIZED, xv, yv)}
    print("RESULT", json.dumps(res))
    open(f"{ROOT}/results/hailo_{arch}_{tag}.json", "w").write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
