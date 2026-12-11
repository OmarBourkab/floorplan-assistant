"""Optional 3D voxel detailing network (WBS 5.3, time-boxed weeks 6-9).

    python scripts/train_detail_net.py --out checkpoints/detail_net.pt --plans 2000 --grid 64 --steps 20000
CPU smoke test:
    python scripts/train_detail_net.py --tiny --out runs/smoke/detail_net.pt
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpa.config import load_config, seed_everything  # noqa: E402
from fpa.geometry.rules import validate  # noqa: E402
from fpa.geometry.vectorize import VecParams, vectorize  # noqa: E402
from fpa.preprocessing.rasterize import Canvas, render_plan  # noqa: E402
from fpa.preprocessing.store import iter_plans  # noqa: E402
from fpa.threed.detail_net import UNet3D, masked_bce, plan_to_grid, synth_roof  # noqa: E402


def build_set(data, split, n, grid, cfg, rng):
    cv = Canvas(512, 20.0)
    vp = VecParams.from_cfg(cfg)
    X = []
    for p in iter_plans(data, split=split, limit=n):
        try:
            plan = vectorize(render_plan(p, cv), cv, vp)
        except Exception:
            continue
        occ, _, _ = plan_to_grid(plan, cfg["rules"], grid)
        X.append((occ, synth_roof(occ, rng)))
    return X


def to_batch(items, device):
    frozen = torch.tensor(np.stack([o for o, _ in items]), dtype=torch.float32, device=device)
    tgt = torch.tensor(np.stack([t for _, t in items]), dtype=torch.float32, device=device)
    free = 1 - frozen
    return torch.stack([frozen, free], 1), tgt, free


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/plans.jsonl")
    ap.add_argument("--out", default="checkpoints/detail_net.pt")
    ap.add_argument("--plans", type=int, default=2000)
    ap.add_argument("--grid", type=int, default=64)
    ap.add_argument("--base", type=int, default=16)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--tiny", action="store_true")
    a = ap.parse_args()
    if a.tiny:
        a.plans, a.grid, a.steps, a.batch, a.base = 6, 32, 6, 2, 8
    cfg = load_config()
    seed_everything(42)
    rng = np.random.default_rng(42)
    device = "cuda" if torch.cuda.is_available() and not a.tiny else "cpu"
    t0 = time.time()
    train = build_set(a.data, "train", a.plans, a.grid, cfg, rng)
    val = build_set(a.data, "val", max(2, a.plans // 10), a.grid, cfg, rng)
    print(f"built {len(train)} train / {len(val)} val grids in {time.time() - t0:.0f}s")
    net = UNet3D(a.base).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr)
    log = []
    for step in range(1, a.steps + 1):
        idx = rng.choice(len(train), a.batch)
        x, y, free = to_batch([train[i] for i in idx], device)
        loss = masked_bce(net(x), y, free)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % max(1, a.steps // 10) == 0 or step == a.steps:
            with torch.no_grad():
                xv, yv, fv = to_batch(val, device)
                pv = net(xv)
                vl = masked_bce(pv, yv, fv).item()
                frozen_kept = bool(((torch.sigmoid(pv) > 0.5) | (xv[:, 0] > 0.5)).float().ge(xv[:, 0]).all())
            log.append({"step": step, "loss": loss.item(), "val_loss": vl})
            print(f"step {step} loss {loss.item():.4f} val {vl:.4f} frozen-voxels-preserved={frozen_kept}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": net.state_dict(), "base": a.base, "grid": a.grid}, a.out)
    Path(a.out).with_suffix(".json").write_text(json.dumps({"log": log, "args": vars(a)}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
