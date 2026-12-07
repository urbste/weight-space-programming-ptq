"""Export SmallCNN (unfolded, with BatchNorm) to ONNX and write the data the Hailo DFC needs, NHWC float32 normalized:
calibration set (1,024 training images, the same draw as analysis/ptq_calibrated.py), the 5k val split and the 10k test set.

python hailo/export_onnx.py   -> hailo/work/smallcnn.onnx, calib.npy, val.npy, val_y.npy, test.npy, test_y.npy
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data import load_raw, normalize  # noqa: E402
from model import SmallCNN  # noqa: E402

OUT = ROOT / "hailo/work"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = SmallCNN().eval()
    m.load_state_dict(torch.load(ROOT / "checkpoints/small_e500.pt", map_location="cpu", weights_only=False)["state_dict"])
    torch.onnx.export(m, torch.zeros(1, 3, 32, 32), OUT / "smallcnn.onnx", input_names=["input"], output_names=["logits"],
                      opset_version=13, do_constant_folding=True, dynamo=False)
    val_idx = np.load(ROOT / "exports/val_idx.npy")
    (x_tr, y_tr), (x_te, y_te) = load_raw(str(ROOT / "data"))
    train_idx = np.setdiff1d(np.arange(50000), val_idx)
    calib = normalize(x_tr[np.random.default_rng(0).choice(train_idx, 1024, replace=False)])
    nhwc = lambda a: np.ascontiguousarray(a.transpose(0, 2, 3, 1)).astype(np.float32)  # noqa: E731
    np.save(OUT / "calib.npy", nhwc(calib))
    np.save(OUT / "val.npy", nhwc(normalize(x_tr[val_idx])))
    np.save(OUT / "val_y.npy", y_tr[val_idx])
    np.save(OUT / "test.npy", nhwc(normalize(x_te)))
    np.save(OUT / "test_y.npy", y_te)
    with torch.no_grad():
        acc = (m(torch.from_numpy(normalize(x_te))).argmax(1).numpy() == y_te).mean()
    print(f"torch test acc {acc * 100:.2f}%  -> {OUT}")


if __name__ == "__main__":
    main()
