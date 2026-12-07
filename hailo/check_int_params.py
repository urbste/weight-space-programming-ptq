import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from har_lib import LAYERS, Har, k
h = Har(); p = h.p0
for L in LAYERS:
    q = h.codes(L); qk = p[k(L, "conv_op/quant_kernel")].reshape(q.shape); sh = float(p[k(L, "conv_op/weight_placement_shift")])
    b = p[k(L, "bias")]; b0 = p[k(L, "bias_add_op/bias_0")]; A = p[k(L, "bias_add_op/output_scale:0")]
    fac = float(p[k(L, "bias_add_op/bias_factor_0")])
    print(L, "quant_kernel == q*2^shift:", bool(np.array_equal(qk, q * 2 ** sh)), "| bias_0 == rint(b/A):", bool(np.array_equal(b0, np.rint(b / A))),
          "| b0 range", float(b0.min()), float(b0.max()), "factor", fac, "| max|b/A - b0|", round(float(np.abs(b / A - b0).max()), 3))
L = "conv1"; q = h.codes(L); b = p[k(L, "bias")]; b0 = p[k(L, "bias_add_op/bias_0")]; A = p[k(L, "bias_add_op/output_scale:0")]
zp = float(p["smallcnn/conv1/conv_op/input_zero_point:0:0"]) if "smallcnn/conv1/conv_op/input_zero_point:0:0" in p else None
print("zp", zp, [kk for kk in p if "conv1/conv_op/input_zero" in kk or "conv1/bias_add_op/input_zero" in kk])
res = b0 - b / A; sq = q.sum((0, 1, 2))
print("residual", np.round(res, 2)); print("sum q", sq); print("ratio", np.round(res / sq, 3))
