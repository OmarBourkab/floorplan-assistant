"""Data pipeline (WBS 3.1): ResPlan -> filtered, harmonised, split, derived.

    python scripts/preprocess.py --resplan data/raw/ResPlan.pkl --splits data/raw/split.json

Outputs data/processed/plans.jsonl, manifest.json (checksums, parameters,
reject counts, split sizes) and a few sample renders. Deterministic (seed 42);
re-running gives identical checksums (FR-DATA-11).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpa.config import config_hash, load_config  # noqa: E402
from fpa.palette import to_rgb  # noqa: E402
from fpa.preprocessing.derive import derive_spec, make_briefs  # noqa: E402
from fpa.preprocessing.rasterize import Canvas, render_plan  # noqa: E402
from fpa.preprocessing.resplan import convert, load_resplan  # noqa: E402
from fpa.preprocessing.store import dump_plan  # noqa: E402
from fpa.geometry.vectorize import VecParams, VectorizationError, vectorize  # noqa: E402

HASH_CANVAS = Canvas(64, 64 / 25.6)
HINT_CANVAS = Canvas(512, 20.0)
VEC = VecParams.from_cfg(load_config())


def bearing_hints(p: dict) -> list[list[float]]:
    """Bearing interior walls of the ground-truth plan, found by the same
    vectorizer and bearing rule as at inference time."""
    try:
        vp = vectorize(render_plan(p, HINT_CANVAS), HINT_CANVAS, VEC)
    except VectorizationError:
        return []
    return [[*w.a, *w.b] for w in vp.walls if w.bearing and not w.exterior]


def dihedral_hash(lab: np.ndarray) -> str:
    """Canonical hash under the 8 flips/rotations (duplicate detection, FR-DATA-02)."""
    vs = []
    for k in range(4):
        r = np.rot90(lab, k)
        vs += [r.tobytes(), np.fliplr(r).tobytes()]
    return hashlib.md5(min(vs)).hexdigest()


def work(rec):
    try:
        p = convert(rec)
        if p is None or "reject" in p:
            return {"reject": (p or {}).get("reject", "unknown"), "id": int(rec.get("id", -1))}
        p["spec"] = derive_spec(p)
        n_room = len(p["spec"].rooms)
        if n_room < 3 or n_room > 16:
            return {"reject": "room_count", "id": p["id"]}
        if not (25 <= p["spec"].total_area <= 400):
            return {"reject": "area_outlier", "id": p["id"]}
        p["briefs"] = make_briefs(p["spec"], n=3, seed=p["id"])
        p["hash"] = dihedral_hash(render_plan(p, HASH_CANVAS))
        p["hints"] = bearing_hints(p)
        return dump_plan(p)
    except Exception as e:  # corrupted / invalid geometry (FR-DATA-01)
        return {"reject": f"error:{type(e).__name__}", "id": int(rec.get("id", -1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resplan", default="data/raw/ResPlan.pkl")
    ap.add_argument("--splits", default="data/raw/split.json")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    cfg = load_config()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data = load_resplan(a.resplan)
    splits = json.load(open(a.splits, encoding="utf-8"))
    split_of = {}
    for k in ("train", "val", "test"):
        for i in splits[k]:
            split_of[int(i)] = k
    aug = {int(i) for i in splits.get("augmented", [])}
    data = [d for d in data if int(d["id"]) not in aug]  # augmented copies are excluded
    if a.limit:
        data = data[: a.limit]
    print(f"loaded {len(data)} plans in {time.time() - t0:.1f}s", flush=True)
    rejects = collections.Counter()
    kept, seen_hash = [], {}
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap(work, data, chunksize=32)):
            if "reject" in r:
                rejects[r["reject"]] += 1
                continue
            r["split"] = split_of.get(r["id"], "train")
            # duplicates (incl. mirrored/rotated) all go to the split of the first copy
            if r["hash"] in seen_hash:
                rejects["duplicate"] += 1
                continue
            seen_hash[r["hash"]] = r["split"]
            kept.append(r)
            if i % 2000 == 0:
                print(f"  {i}/{len(data)} kept={len(kept)} {time.time() - t0:.0f}s", flush=True)
    kept.sort(key=lambda r: r["id"])
    path = out / "plans.jsonl"
    with open(path, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    # leakage check (Section 4.6): no id / hash in two splits
    by = collections.defaultdict(set)
    for r in kept:
        by[r["split"]].add(r["hash"])
    overlap = sum(len(by[x] & by[y]) for x, y in (("train", "val"), ("train", "test"), ("val", "test")))
    stats = collections.Counter(r["split"] for r in kept)
    manifest = {
        "source": "ResPlan (CC BY 4.0) https://github.com/m-agour/ResPlan",
        "input_sha256": hashlib.sha256(Path(a.resplan).read_bytes()).hexdigest(),
        "output_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "config_hash": config_hash(cfg),
        "n_input": len(data), "n_kept": len(kept), "splits": dict(stats),
        "rejects": dict(rejects), "cross_split_hash_overlap": overlap,
        "seconds": round(time.time() - t0, 1),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    # sample renders for inspection
    from fpa.preprocessing.store import load_plan

    cv = Canvas(cfg["raster"]["size"], cfg["raster"]["px_per_m"])
    (out / "samples").mkdir(exist_ok=True)
    for r in kept[:8]:
        img = to_rgb(render_plan(load_plan(r), cv))
        cv2.imwrite(str(out / "samples" / f"{r['id']}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))


if __name__ == "__main__":
    main()
