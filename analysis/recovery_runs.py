"""Cumulative test accuracy of new P2 runs (runs/p2_*/reply.txt) after applying the edits up to each layer.

python analysis/recovery_runs.py   -> results/layerwise_gpt.json  {label: [RTN, +conv1, +conv2, +conv3, +conv4, +fc]}
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "llm")]
os.chdir(ROOT)
from eval_layerwise import chunk_blocks  # noqa: E402
from eval_llm import apply_edits  # noqa: E402
from evaluate import get_data, predict  # noqa: E402
from ptq_eval import load_layers  # noqa: E402
from quant import LAYERS, dequantize  # noqa: E402

PRETTY = {"gpt-6.2-sol": "GPT-6.2-Sol", "gpt-6.2-astra": "GPT-6.2-Astra", "gpt-6.1-terra": "GPT-6.1-Terra", "deepseek-v4-pro": "DeepSeek V4 Pro",
          "opus-5-5": "Opus 5.5", "sonnet-5-5": "Sonnet 5.5"}


def main():
    q0 = load_layers("exports/rtn_int4.npz")
    xt, yt = get_data(np.load("exports/val_idx.npy"))["test"]
    acc = lambda q: round(float((predict(dequantize(q), xt) == yt).mean() * 100), 2)  # noqa: E731
    out = {}
    for reply in sorted(r for r in Path("runs").glob("p2_*/reply.txt") if (r.parent / "audit.json").exists()):
        parts = reply.parent.name.split("_")[1:]
        label = PRETTY.get(parts[0], parts[0]) + "".join(f" ({p.replace('run', 'run ')})" for p in parts if p.startswith("run"))
        blocks = chunk_blocks(reply.read_text(encoding="utf-8", errors="replace"))
        lines = [l for k in sorted(blocks) for l in blocks[k]]
        curve = [acc(q0)]
        for n in LAYERS:
            upto = LAYERS[:LAYERS.index(n) + 1]
            q, _ = apply_edits(q0, [l for l in lines if l.split()[1] in upto], 4)
            curve.append(acc(q))
        out[label] = curve
        print(reply.parent.name, curve)
    Path("results/layerwise_gpt.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
