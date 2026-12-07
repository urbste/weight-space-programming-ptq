"""Level 3 (AdaRound) against the original float weights (same steps as level 0): how many of its kernels are balanced, and
what forcing kernel balancing onto its codes does. WSL: python hailo/level3_kb.py (about 2 min)."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from edits import kernel_balance, structure, paired, bias_correct
from har_lib import LAYERS, W, Har, data, k

xt, yt = data("test")
h0 = Har()
h3 = Har(f"{W}/smallcnn_hailo10h_w4_o3.har")
nat = h3.runner.get_params()
for L in LAYERS:
    key = k(L, "kernel")
    if key in nat.keys():
        print(L, "native==o0 float:", float(np.abs(np.asarray(nat[key]) - h0.p0[key]).max()), flush=True)
c3 = {L: h3.codes(L) for L in LAYERS}
b3 = {L: h3.p0[k(L, "bias")].copy() for L in LAYERS}
print("o3 codes vs original floats, structure:", structure(h0, c3), flush=True)
print("codes differing from RTN:", {L: int((c3[L] != h0.codes(L)).sum()) for L in LAYERS}, flush=True)
p3 = h3.accuracy(h3.p0, xt, yt)[1] == yt
kb = kernel_balance(h0, c3)
print("codes kb changes:", {L: int((kb[L] != c3[L]).sum()) for L in LAYERS}, flush=True)
a, p = h3.accuracy(h3.with_codes(kb, b3), xt, yt)
print("o3 + kernel balance (orig floats)", a, paired(p == yt, p3), flush=True)
