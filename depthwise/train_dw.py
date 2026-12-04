"""Train the depthwise-separable net with the exact SmallCNN recipe (same split, augmentation, SGD + Nesterov,
lr 0.1, wd 5e-4, OneCycleLR, batch 128, 500 epochs, model selection on the 5k val split).

python depthwise/train_dw.py   -> checkpoints/dwsep_e500.pt, dwsep_e500.npz (state dict + val_idx, numpy)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "depthwise")]
from data import MEAN, STD, load_raw  # noqa: E402
from model_dw import DWSepCNN  # noqa: E402
from train import accuracy, augment  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=500)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=str(ROOT / "checkpoints/dwsep_e500.pt"))
    a = p.parse_args()

    torch.manual_seed(a.seed)
    dev = "cuda"
    (x_all, y_all), (x_te, y_te) = load_raw(str(ROOT / "data"))
    perm = torch.randperm(len(x_all), generator=torch.Generator().manual_seed(0)).numpy()  # same split as SmallCNN
    val_idx, train_idx = perm[:5000], perm[5000:]
    assert np.array_equal(val_idx, np.load(ROOT / "exports/val_idx.npy"))
    x_tr, y_tr = torch.from_numpy(x_all[train_idx]).to(dev), torch.from_numpy(y_all[train_idx]).to(dev)
    norm = lambda z: torch.from_numpy((z - MEAN.reshape(1, 3, 1, 1)) / STD.reshape(1, 3, 1, 1)).float().to(dev)  # noqa: E731
    x_val, y_val = norm(x_all[val_idx]), torch.from_numpy(y_all[val_idx]).to(dev)
    steps = len(x_tr) // a.batch_size

    model = DWSepCNN().to(dev)
    nw = sum(m.weight.numel() for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear)))
    print(f"weights {nw:,}  params {sum(q.numel() for q in model.parameters()):,}", flush=True)
    opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9, nesterov=True, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, epochs=a.epochs, steps_per_epoch=steps)
    crit, gen = nn.CrossEntropyLoss(), torch.Generator().manual_seed(a.seed)
    out = Path(a.out)
    log = out.with_name(out.stem + "_log.jsonl")
    log.unlink(missing_ok=True)
    best = 0.0
    for ep in range(1, a.epochs + 1):
        t0 = time.time()
        model.train()
        order = torch.randperm(len(x_tr), generator=gen).to(dev)
        tot = torch.zeros((), device=dev)
        for i in range(steps):
            idx = order[i * a.batch_size:(i + 1) * a.batch_size]
            loss = crit(model(augment(x_tr[idx], gen)), y_tr[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.detach()
        va = accuracy(model, x_val, y_val)
        if va > best:
            best = va
            torch.save({"state_dict": model.state_dict(), "epoch": ep, "val_acc": va}, out)
        rec = {"epoch": ep, "loss": tot.item() / steps, "val_acc": va, "sec": round(time.time() - t0, 2)}
        with open(log, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if ep % 10 == 0 or ep == 1:
            print(f"epoch {ep:3d}  loss {rec['loss']:.4f}  val {va:.4f}  best {best:.4f}  {rec['sec']}s", flush=True)

    ck = torch.load(out, map_location=dev, weights_only=False)
    model.load_state_dict(ck["state_dict"])
    te = accuracy(model, norm(x_te), torch.from_numpy(y_te).to(dev))
    print(f"best epoch {ck['epoch']}  val {ck['val_acc']:.4f}  test {te:.4f}", flush=True)
    np.savez(out.with_suffix(".npz"), val_idx=val_idx, epoch=ck["epoch"], val_acc_torch=ck["val_acc"],
             test_acc_torch=te, **{f"sd.{k}": v.cpu().numpy() for k, v in ck["state_dict"].items()})


if __name__ == "__main__":
    main()
