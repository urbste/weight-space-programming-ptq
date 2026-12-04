"""Do edits of the translated (integer) params reach the emulator? Compare SDK_QUANTIZED and SDK_BIT_EXACT before and
after zeroing conv1's kernel and after a single-code change."""
import numpy as np
from hailo_sdk_client import ClientRunner, InferenceContext
W = "/mnt/c/Users/rayen/Desktop/weight-space-programming-ptq/hailo/work"
xt, yt = np.load(f"{W}/test.npy")[:2000], np.load(f"{W}/test_y.npy")[:2000]

def acc(r, kind):
    with r.infer_context(kind) as ctx:
        out = r.infer(ctx, xt, batch_size=500)
    return round(100 * float((np.asarray(out).reshape(len(xt), -1).argmax(1) == yt).mean()), 2), np.asarray(out).reshape(len(xt), -1)

r = ClientRunner(har=f"{W}/smallcnn_hailo10h_w4_o0.har", hw_arch="hailo10h")
base_q, oq = acc(r, InferenceContext.SDK_QUANTIZED)
base_b, ob = acc(r, InferenceContext.SDK_BIT_EXACT)
print("unmodified  quantized", base_q, " bit-exact", base_b, " max |logit diff| q vs bitexact", float(np.abs(oq - ob).max()))
p = dict(r.get_params_translated())
k = "smallcnn/conv1/kernel:0"
p2 = dict(p); p2[k] = np.zeros_like(p[k])
r.load_params(p2, params_kind="translated")
print("conv1 zeroed: quantized", acc(r, InferenceContext.SDK_QUANTIZED)[0], " bit-exact", acc(r, InferenceContext.SDK_BIT_EXACT)[0])
p3 = dict(p); kk = p[k].copy(); kk[1, 1, 0, 0] = kk[1, 1, 0, 0] - 2; p3[k] = kk
r.load_params(p3, params_kind="translated")
aq, o3 = acc(r, InferenceContext.SDK_QUANTIZED)
print("one code -2: quantized", aq, " logits changed:", float(np.abs(o3 - oq).max()))
kk = p[k].copy(); kk[1, 1, 0, 0] += 1; p4 = dict(p); p4[k] = kk
r.load_params(p4, params_kind="translated")
print("odd value accepted? quantized", acc(r, InferenceContext.SDK_QUANTIZED)[0])
