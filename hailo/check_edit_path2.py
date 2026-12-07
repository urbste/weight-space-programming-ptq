import numpy as np
from hailo_sdk_client import ClientRunner, InferenceContext
from hailo_sdk_common.model_params.model_params import ModelParams
W = "/mnt/c/Users/rayen/Desktop/weight-space-programming-ptq/hailo/work"
xt, yt = np.load(f"{W}/test.npy")[:2000], np.load(f"{W}/test_y.npy")[:2000]
def acc(r, kind=InferenceContext.SDK_QUANTIZED):
    with r.infer_context(kind) as ctx:
        out = np.asarray(r.infer(ctx, xt, batch_size=500)).reshape(len(xt), -1)
    return round(100 * float((out.argmax(1) == yt).mean()), 2), out
r = ClientRunner(har=f"{W}/smallcnn_hailo10h_w4_o0.har", hw_arch="hailo10h")
b = r._sdk_backend
p0 = dict(b.get_params_hailo_optimized().params) if hasattr(b.get_params_hailo_optimized(), "params") else {k: b.get_params_hailo_optimized()[k] for k in b.get_params_hailo_optimized().keys()}
a0, o0 = acc(r); print("base", a0, "bitexact", acc(r, InferenceContext.SDK_BIT_EXACT)[0])
def trial(name, edit):
    p = {k: np.array(v, copy=True) for k, v in p0.items()}
    edit(p)
    b.load_params(ModelParams(p))
    a, o = acc(r); ab, _ = acc(r, InferenceContext.SDK_BIT_EXACT)
    print(f"{name:40s} quantized {a}  bitexact {ab}  max|dlogit| {float(np.abs(o - o0).max()):.3f}")
trial("quant_kernel conv1 -> 0", lambda p: p.__setitem__("smallcnn/conv1/conv_op/quant_kernel:0", np.zeros_like(p["smallcnn/conv1/conv_op/quant_kernel:0"])))
trial("float kernel conv1 -> 0", lambda p: p.__setitem__("smallcnn/conv1/kernel:0", np.zeros_like(p["smallcnn/conv1/kernel:0"])))
def one(p):
    k = p["smallcnn/conv2/conv_op/quant_kernel:0"]; k[1, 1, 0, 0] -= 2
trial("quant_kernel conv2 one code -2", one)
def bias(p):
    k = p["smallcnn/conv2/bias_add_op/bias_0:0"]; k[:] = k + 2000
trial("bias_0 conv2 +2000", bias)
trial("float bias conv2 +5", lambda p: p.__setitem__("smallcnn/conv2/bias:0", p["smallcnn/conv2/bias:0"] + 5))
