"""Look at what the trained diffusion generator draws, and why its plans fail.

    python scripts/diagnose_diffusion.py                      # 3 test briefs, 1 batch each
    python scripts/diagnose_diffusion.py --n_briefs 5 --config configs/diffusion.yaml

For each brief: one batch of candidates (no regeneration). Saves, per brief,
one image results/diag/brief_<k>.png with a row per candidate:
conditioning image | model output (palette-snapped) | vectorized plan redrawn
(blank when vectorization failed), and prints the rule violations of every candidate plus a summary of
the most frequent failure reasons.
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpa.config import load_config  # noqa: E402
from fpa.generator.conditioning import Conditioning, layout_prior, render_condition  # noqa: E402
from fpa.geometry.rules import validate  # noqa: E402
from fpa.geometry.vectorize import VecParams, VectorizationError, rasterize_vector, vectorize  # noqa: E402
from fpa.palette import to_rgb  # noqa: E402
from fpa.parser.parse import default_boundary, parse  # noqa: E402
from fpa.preprocessing.rasterize import Canvas  # noqa: E402
from fpa.preprocessing.store import iter_plans  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/diffusion.yaml")
    ap.add_argument("--data", default="data/processed/plans.jsonl")
    ap.add_argument("--n_briefs", type=int, default=3)
    ap.add_argument("--out", default="results/diag")
    ap.add_argument("--control_scale", type=float, default=None, help="override generator.diffusion.control_scale")
    ap.add_argument("--mask_to_site", action="store_true", help="clip the drawing to the site outline")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.control_scale is not None:
        cfg["generator"]["diffusion"]["control_scale"] = a.control_scale
    if a.mask_to_site:
        cfg["generator"]["diffusion"]["mask_to_site"] = True
    from fpa.api.service import make_generator

    gen = make_generator(cfg)
    print(f"generator: {getattr(gen, 'name', type(gen).__name__)}, resolution {getattr(gen, 'res', '?')}, "
          f"ControlNet {'loaded' if getattr(gen, 'controlnet', None) is not None else 'NOT loaded'}, "
          f"control scale {getattr(gen, 'control_scale', '-')}, mask to site {getattr(gen, 'mask_to_site', '-')}", flush=True)
    canvas = Canvas(cfg["raster"]["size"], cfg["raster"]["px_per_m"])
    vp = VecParams.from_cfg(cfg)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    reasons = collections.Counter()
    n_ok = n_all = 0
    for k, p in enumerate(iter_plans(a.data, split="test", limit=a.n_briefs)):
        brief = p["briefs"][0]
        spec = parse(brief)
        if spec.storeys > 1:
            spec = spec.floor_spec(0)
        boundary = spec.boundary or default_boundary(spec, k)
        cond = Conditioning(spec=spec, boundary=boundary)
        cond.seeds = layout_prior(spec, boundary, seed=k)
        n = cfg["loop"]["n_candidates"]
        labels = gen.sample(cond, canvas, n, [1000 * k + i for i in range(n)])
        cimg = cv2.resize(render_condition(cond, canvas), (canvas.size, canvas.size), interpolation=cv2.INTER_NEAREST)
        rows = []
        print(f"\nbrief {k}: {brief}\n  spec: {spec.counts()} {spec.total_area} m2, entrance {spec.entrance}")
        for i, lab in enumerate(labels):
            n_all += 1
            try:
                plan = vectorize(lab, canvas, vp)
                rep = validate(plan, cfg["rules"])
                redraw = to_rgb(rasterize_vector(plan, canvas))
                got = collections.Counter(r.type for r in plan.rooms)
                if rep.valid:
                    n_ok += 1
                    print(f"  candidate {i}: VALID, rooms {dict(got)}")
                else:
                    for v in rep.violations:
                        reasons[v.rule] += 1
                    print(f"  candidate {i}: {len(rep.violations)} violation(s), rooms {dict(got)}")
                    for v in rep.violations[:6]:
                        print(f"      - {v.rule}: {v.message}")
            except VectorizationError as e:
                reasons["vectorization"] += 1
                redraw = np.full_like(cimg, 255)
                print(f"  candidate {i}: vectorization failed: {e}")
            rows.append(np.hstack([cimg, to_rgb(lab), redraw]))
        img = np.vstack(rows)
        cv2.imwrite(str(out / f"brief_{k}.png"), cv2.cvtColor(cv2.resize(img, None, fx=0.5, fy=0.5), cv2.COLOR_RGB2BGR))
    print(f"\n{n_ok}/{n_all} candidates valid in one batch")
    print("most frequent failure reasons:", dict(reasons.most_common()))
    print(f"pictures: {out.resolve()} (columns: conditioning | model output | vectorized plan)")


if __name__ == "__main__":
    main()
