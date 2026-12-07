import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from har_lib import LAYERS, Har, k
h = Har()
p = h.with_codes({L: h.codes(L) for L in LAYERS}, {L: h.p0[k(L, "bias")] for L in LAYERS})
bad = [key for key in h.p0 if not np.array_equal(np.asarray(p[key]), np.asarray(h.p0[key]))]
print("identity rewrite: params differing from the original HAR:", bad)
