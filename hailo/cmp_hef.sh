source ~/.venvs/hailo55/bin/activate; export CUDA_VISIBLE_DEVICES='' TF_CPP_MIN_LOG_LEVEL=3
cd /mnt/c/Users/rayen/Desktop/weight-space-programming-ptq
python - <<'P' 2>&1 | grep -v '^\[warning\]\|^\[info\]\|^I0000\|^WARNING: All'
import sys; sys.path.insert(0, "hailo")
import numpy as np
from har_lib import Har, LAYERS, k, W, data
from edits import kernel_balance
h = Har(); c0 = {L: h.codes(L) for L in LAYERS}
h.save(h.with_codes(c0), f"{W}/selftest/id.har")
h.save(h.with_codes(kernel_balance(h, c0)), f"{W}/selftest/kb.har")
xt, yt = data("test")
for n in ("id", "kb"):
    h2 = Har(f"{W}/selftest/{n}.har"); print(n, "reloaded acc", h2.accuracy(h2.p0, xt, yt)[0],
        "translated kernel == 2*codes", all(np.array_equal(np.asarray(h2.backend.get_params_translated()[f"smallcnn/{L}/kernel:0"]).reshape(-1), (h2.codes(L)*2**float(h2.p0[k(L,'conv_op/weight_placement_shift')])).reshape(-1)) for L in LAYERS))
P
for n in id kb; do python hailo/compile_har.py hailo/work/selftest/$n.har hailo/work/selftest/$n.hef > hailo/work/selftest/compile_$n.log 2>&1; tail -1 hailo/work/selftest/compile_$n.log; done
python - <<'P'
d = "hailo/work/selftest/"; o = open(d + "o0.hef", "rb").read()
for n in ("id", "kb"):
    b = open(d + n + ".hef", "rb").read(); print(n, "vs o0 differing bytes", sum(x != y for x, y in zip(o, b)), len(o), len(b))
P
