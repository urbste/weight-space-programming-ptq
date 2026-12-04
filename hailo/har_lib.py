"""Read and edit the integer network inside a quantized Hailo HAR, and score it in the DFC emulator (WSL, hailo55 venv).

The DFC emulator (SDK_QUANTIZED / SDK_BIT_EXACT) rebuilds the integer network from the HAR's hailo-optimized params:
the float kernel `<layer>/kernel:0` is re-rounded with `<layer>/conv_op/kernel_scale:0` (codes stored in
`conv_op/quant_kernel:0` are ignored), and the float bias `<layer>/bias:0` is re-quantized. An integer code q is
therefore set by writing kernel = q * kernel_scale exactly; this is how every edit and every code-side baseline is
applied, so all of them go through the same emulator path as Hailo's own quantization.
"""
import numpy as np
from hailo_sdk_client import ClientRunner, InferenceContext
from hailo_sdk_common.model_params.model_params import ModelParams

ROOT = "/mnt/c/Users/rayen/Desktop/weight-space-programming-ptq"
W = f"{ROOT}/hailo/work"
NET = "smallcnn"
LAYERS = ("conv1", "conv2", "conv3", "conv4", "dense_conv5")


def k(layer, name):
    return f"{NET}/{layer}/{name}:0"


class Har:
    def __init__(self, har=f"{W}/smallcnn_hailo10h_w4_o0.har", arch="hailo10h"):
        self.runner = ClientRunner(har=har, hw_arch=arch)
        self.backend = self.runner._sdk_backend
        hp = self.backend.get_params_hailo_optimized()
        self.p0 = {key: np.array(hp[key], copy=True) for key in hp.keys()}

    # ------------------------------------------------------------------ integer view
    def bits(self, layer, p=None):
        return int((p or self.p0)[k(layer, "conv_op/weight_bits")])

    def qrange(self, layer, p=None):
        b = self.bits(layer, p)
        return -(2 ** (b - 1)), 2 ** (b - 1) - 1

    def step(self, layer, p=None):
        """Per-weight quantization step, broadcast to the kernel shape (kh, kw, cin, cout) or (cin, cout)."""
        p = p or self.p0
        w = p[k(layer, "kernel")]
        ks = p[k(layer, "conv_op/kernel_scale")]
        return np.broadcast_to(ks, w.shape) if ks.ndim < w.ndim else ks

    def codes(self, layer, p=None):
        p = p or self.p0
        lo, hi = self.qrange(layer, p)
        return np.clip(np.rint(p[k(layer, "kernel")] / self.step(layer, p)), lo, hi).astype(np.int64)

    def u(self, layer, p=None):
        """Float weights in units of the step (the unrounded codes)."""
        p = p or self.p0
        return p[k(layer, "kernel")].astype(np.float64) / self.step(layer, p)

    def with_codes(self, codes: dict, biases: dict | None = None, p=None):
        """New param dict with the given integer codes (layer -> array) and float biases (layer -> array)."""
        p = {key: np.array(v, copy=True) for key, v in (p or self.p0).items()}
        for layer, q in codes.items():
            lo, hi = self.qrange(layer, p)
            q = np.asarray(q)
            assert q.shape == p[k(layer, "kernel")].shape and q.min() >= lo and q.max() <= hi, layer
            p[k(layer, "kernel")] = (q * self.step(layer, p)).astype(np.float32)
        for layer, b in (biases or {}).items():
            p[k(layer, "bias")] = np.asarray(b, dtype=np.float32)
        # keep the stored integer fields consistent with the float ones (the emulator ignores them; the compiler may
        # not): quant_kernel = q * 2^placement_shift, bias_0 = rint(bias / A - zp_in * sum of the row's codes)
        # (relations checked on the unedited HAR, hailo/check_int_params.py)
        for layer in set(codes) | set(biases or {}):
            q = self.codes(layer, p)
            qk = p[k(layer, "conv_op/quant_kernel")]
            p[k(layer, "conv_op/quant_kernel")] = (q * 2 ** float(p[k(layer, "conv_op/weight_placement_shift")])
                                                   ).reshape(qk.shape).astype(qk.dtype)
            zp = float(p.get(k(layer, "conv_op/input_zero_point:0"), 0.0))
            qsum = q.reshape(-1, q.shape[-1]).sum(0)
            b0 = p[k(layer, "bias_add_op/bias_0")]
            p[k(layer, "bias_add_op/bias_0")] = np.rint(p[k(layer, "bias")] / p[k(layer, "bias_add_op/output_scale:0")]
                                                        - zp * qsum).astype(b0.dtype)
        return p

    def save(self, p, path):
        """Save a HAR whose hailo-optimized params are p (what the emulator runs) and whose translated params (what
        the compiler builds the HEF from) hold the same integer codes and biases."""
        tr = self.backend.get_params_translated()
        t = {key: np.array(tr[key], copy=True) for key in tr.keys()}
        for L in LAYERS:
            qk, b0 = p[k(L, "conv_op/quant_kernel")], p[k(L, "bias_add_op/bias_0")]
            for name, val in (("kernel", qk), ("bias", b0), ("bias_q", b0)):
                key = f"{NET}/{L}/{name}:0"
                assert t[key].shape == val.shape or t[key].size == val.size, key
                assert np.abs(val).max() <= np.iinfo(t[key].dtype).max, key
                t[key] = val.reshape(t[key].shape).astype(t[key].dtype)
        self.backend.load_params(ModelParams(p))
        self.backend.load_params(ModelParams(t))
        self.runner.save_har(str(path))
        self.backend._inference_flow = None

    # ------------------------------------------------------------------ emulator
    def logits(self, p, x, kind=InferenceContext.SDK_QUANTIZED):
        self.backend.load_params(ModelParams(p))
        self.backend._inference_flow = None  # the backend reuses the built emulator until the context changes
        with self.runner.infer_context(kind) as ctx:
            out = self.runner.infer(ctx, x, batch_size=500)
        return np.asarray(out).reshape(len(x), -1)

    def accuracy(self, p, x, y, kind=InferenceContext.SDK_QUANTIZED):
        pred = self.logits(p, x, kind).argmax(1)
        return round(100 * float((pred == y).mean()), 2), pred


def data(split):
    return np.load(f"{W}/{split}.npy"), np.load(f"{W}/{split}_y.npy")
