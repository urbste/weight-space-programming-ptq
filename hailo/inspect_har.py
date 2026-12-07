import sys, numpy as np
from hailo_sdk_client import ClientRunner
W = "/mnt/c/Users/rayen/Desktop/weight-space-programming-ptq/hailo/work"
r = ClientRunner(har=f"{W}/smallcnn_hailo10h_w4_o0.har", hw_arch="hailo10h")
p = r.get_params_translated()
for k in sorted(p.keys()):
    v = np.asarray(p[k])
    s = f"{k:60s} {str(v.dtype):8s} {str(v.shape):18s}"
    if v.size <= 12: s += " " + np.array2string(v.ravel(), precision=5, max_line_width=200)
    else: s += f" min {v.min():.4g} max {v.max():.4g} uniq {len(np.unique(v))}"
    print(s)
hn = r.get_hn_dict()
import json
print(json.dumps(hn["layers"]["smallcnn/conv2"], indent=0)[:2500])
