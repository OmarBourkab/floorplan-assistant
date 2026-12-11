"""Find the training plans that pass every structural rule (for filtered
fine-tuning of the ControlNet, Option A).

    python scripts/find_feasible.py                  # -> data/processed/feasible_ids.json
    python scripts/find_feasible.py --workers 6

Each train / val plan is drawn as the model sees it, vectorized and checked by
the same rule engine as generated plans (span, room size, load path, egress).
The ids of the plans that pass are written as {"train": [...], "val": [...]}
together with counts and the failure reasons of the others. Train with them:

    python scripts/train_controlnet.py --lora_dir checkpoints/lora --init_controlnet checkpoints/controlnet \\
        --only_ids data/processed/feasible_ids.json --out checkpoints/controlnet_feasible \\
        --resolution 384 --batch_size 1 --grad_accum 16 --max_steps 1500 --warmup 100
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_STATE = {}


def _init():
    from fpa.config import load_config
    from fpa.geometry.vectorize import VecParams
    from fpa.preprocessing.rasterize import Canvas

    cfg = load_config()
    _STATE.update(cfg=cfg, vp=VecParams.from_cfg(cfg), canvas=Canvas(cfg["raster"]["size"], cfg["raster"]["px_per_m"]))


def check(plan: dict) -> tuple[int, str, list[str]]:
    from fpa.geometry.rules import validate
    from fpa.geometry.vectorize import VectorizationError, vectorize
    from fpa.preprocessing.rasterize import render_plan

    try:
        vp = vectorize(render_plan(plan, _STATE["canvas"]), _STATE["canvas"], _STATE["vp"])
    except VectorizationError:
        return plan["id"], plan["split"], ["vectorization"]
    rep = validate(vp, _STATE["cfg"]["rules"])
    return plan["id"], plan["split"], sorted({v.rule for v in rep.violations})


def main():
    from fpa.preprocessing.store import iter_plans

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/plans.jsonl")
    ap.add_argument("--out", default="data/processed/feasible_ids.json")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="per split, for a quick test")
    a = ap.parse_args()
    plans = []
    for split in ("train", "val"):
        for p in iter_plans(a.data, split=split, limit=a.limit):
            p["split"] = split
            plans.append(p)
    print(f"checking {len(plans)} plans with {a.workers} workers...", flush=True)
    t0 = time.time()
    ok = {"train": [], "val": []}
    n = collections.Counter()
    fails = collections.Counter()
    with Pool(a.workers, initializer=_init) as pool:
        for i, (pid, split, bad) in enumerate(pool.imap_unordered(check, plans, chunksize=16), 1):
            n[split] += 1
            if bad:
                fails.update(bad)
            else:
                ok[split].append(pid)
            if i % 1000 == 0:
                print(f"  {i}/{len(plans)}  {time.time() - t0:.0f}s  feasible so far: {len(ok['train']) + len(ok['val'])}", flush=True)
    res = {"train": sorted(ok["train"]), "val": sorted(ok["val"]),
           "counts": {s: {"checked": n[s], "feasible": len(ok[s]), "share": round(len(ok[s]) / max(n[s], 1), 4)} for s in ok},
           "failure_rules": {k: round(v / max(sum(n.values()), 1), 4) for k, v in fails.most_common()},
           "seconds": round(time.time() - t0, 1)}
    Path(a.out).write_text(json.dumps(res), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k not in ("train", "val")}, indent=1))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
