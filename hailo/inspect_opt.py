import numpy as np
from hailo_sdk_client import ClientRunner
W = "/mnt/c/Users/rayen/Desktop/weight-space-programming-ptq/hailo/work"
r = ClientRunner(har=f"{W}/smallcnn_hailo10h_w4_o0.har", hw_arch="hailo10h")
p = r._sdk_backend.get_params_hailo_optimized()
print("mode", p.get("mode"), type(p))
for k in sorted(p.keys()):
    if "conv1" in k or k in ("mode", "params_kind"):
        v = np.asarray(p[k]); s = f"{k:75s} {str(v.dtype):8s} {str(v.shape):16s}"
        s += (" " + np.array2string(v.ravel()[:8], precision=5, max_line_width=150)) if v.size else ""
        print(s)
print(len(p.keys()), "keys total")
