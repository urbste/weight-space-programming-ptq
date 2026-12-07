"""Write a synthetic reply (kernel balancing as K lines, plus one fc R line and a few invalid lines) to test eval_har."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from edits import CONVS, kernel_balance
from har_lib import LAYERS, ROOT, Har
h = Har(); c0 = {L: h.codes(L) for L in LAYERS}; kb = kernel_balance(h, c0)
lines = []
for L in CONVS:
    q = kb[L]
    for r in range(q.shape[3]):
        for c in range(q.shape[2]):
            if (q[:, :, c, r] != c0[L][:, :, c, r]).any():
                lines.append(f"K {L} {r} {c} " + " ".join(str(int(v)) for v in q[:, :, c, r].reshape(-1)))
lines.append("R fc 0 " + " ".join(str(int(v)) for v in c0["dense_conv5"][:, 0]))
lines += ["Q conv1 0 0 0 9", "S conv1 0 0.1", "K conv9 0 0 1 1 1 1 1 1 1 1 1"]
out = Path(ROOT) / "hailo/work/selftest"; out.mkdir(exist_ok=True)
(out / "reply.txt").write_text("BEGIN CHUNK 1\n" + "\n".join(lines) + "\nEND CHUNK 1\n")
print(len(lines), "lines")
