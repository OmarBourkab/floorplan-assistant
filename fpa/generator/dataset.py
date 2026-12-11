"""Training examples produced on the fly from the stored plans (Section 6.4):
random flip / 90-degree rotation (orientation field updated), palette-coded
target, conditioning image with jittered seeds (Eq. 11), text prompt.

Multi-storey additions (fpa/building.py). At inference an upper floor gets
the stair core and the bearing walls of the floor below, and no entrance.
ResPlan has one level per home, so the training set teaches the three cues
separately:
- stair core: drawn exactly in the conditioning image whenever the plan has one;
- wall hints: with probability p_hints, a random subset of the plan's own
  bearing walls is drawn as thin lines, so the model learns to put walls on
  hint lines (and to complete the rest);
- upper-floor mode: with probability p_upper, the entrance mark is left out
  and the front door is drawn as solid wall in the target.
"""
from __future__ import annotations

import math
import random

import numpy as np
from shapely import affinity
from shapely.geometry import Polygon

from fpa.generator.conditioning import Conditioning, render_condition
from fpa.palette import to_rgb
from fpa.preprocessing.rasterize import Canvas, render_plan
from fpa.preprocessing.store import iter_plans
from fpa.schema import Spec

ROT_SIDE = {"N": "E", "E": "S", "S": "W", "W": "N"}  # 90 deg clockwise in image coords
FLIP_X = {"E": "W", "W": "E", "N": "N", "S": "S"}


def _tf_geom(g, k: int, flip: bool):
    if g is None or g.is_empty:
        return g
    if flip:
        g = affinity.scale(g, -1, 1, origin=(0, 0))
    # +90 deg in image coords (y down) == clockwise on screen
    return affinity.rotate(g, 90 * k, origin=(0, 0)) if k else g


def augment(plan: dict, k: int, flip: bool) -> dict:
    p = dict(plan)
    for key in ("footprint", "wall", "door", "window", "front_door", "hints"):
        if key in plan:
            p[key] = _tf_geom(plan[key], k, flip)
    p["rooms"] = [(t, _tf_geom(g, k, flip)) for t, g in plan["rooms"]]
    side = plan["spec"].entrance
    if flip:
        side = FLIP_X[side]
    for _ in range(k):
        side = ROT_SIDE[side]
    p["entrance"] = side
    return p


def example(plan: dict, canvas: Canvas, rng: random.Random, train: bool = True, tau: float = 0.1,
            p_hints: float = 0.5, keep_hint: float = 0.7, p_upper: float = 0.15) -> dict:
    k, flip = (rng.randrange(4), rng.random() < 0.5) if train else (0, False)
    p = augment(plan, k, flip)
    has_stair = any(t == "stair" for t, _ in p["rooms"])
    # upper-floor mode is more frequent for plans with a stair core
    upper = train and rng.random() < (min(1.0, 2.5 * p_upper) if has_stair else p_upper)
    p["upper"] = upper
    lab = render_plan(p, canvas)
    spec: Spec = plan["spec"].model_copy(deep=True)
    spec.entrance = p["entrance"]
    fp = p["footprint"]
    minx, miny, maxx, maxy = fp.bounds
    ell = max(maxx - minx, maxy - miny)
    seeds = {}
    from fpa.preprocessing.derive import room_ids

    rooms_sorted = sorted(p["rooms"], key=lambda r: (r[0], -r[1].area))
    for rid, (t, g) in zip(room_ids(rooms_sorted), rooms_sorted):
        c = g.representative_point()
        dx, dy = (rng.uniform(-tau * ell, tau * ell), rng.uniform(-tau * ell, tau * ell)) if train else (0.0, 0.0)
        seeds[rid] = (c.x + dx, c.y + dy)
    stair = next((g for t, g in p["rooms"] if t == "stair"), None)
    hints = []
    if train and rng.random() < p_hints:
        for ln in getattr(p.get("hints"), "geoms", []):
            if rng.random() < keep_hint:
                (x0, y0), (x1, y1) = ln.coords[0], ln.coords[-1]
                hints.append((x0, y0, x1, y1))
    cond = Conditioning(spec=spec, boundary=list(fp.exterior.coords)[:-1], seeds=seeds,
                        stair=list(stair.exterior.coords)[:-1] if stair is not None else None,
                        hints=hints, entrance_mark=not upper, level=1 if upper else 0)
    return {"target": to_rgb(lab), "cond": render_condition(cond, canvas), "prompt": cond.prompt(),
            "brief": rng.choice(plan["briefs"]) if train else plan["briefs"][0], "id": plan["id"]}


class PlanDataset:
    """torch-style dataset (no torch import needed here)."""

    def __init__(self, jsonl: str, split: str, size: int = 512, px_per_m: float | None = None,
                 limit: int | None = None, train: bool = True, seed: int = 42, tau: float = 0.1,
                 stair_repeat: int = 6, ids: set | None = None):
        if ids is None:
            self.plans = list(iter_plans(jsonl, split=split, limit=limit))
        else:  # only the listed plans (e.g. the rule-compliant ones, scripts/find_feasible.py)
            self.plans = [p for p in iter_plans(jsonl, split=split) if p["id"] in ids][:limit]
        if not self.plans:
            raise ValueError(f"no {split} plans left after filtering")
        self.canvas = Canvas(size, px_per_m if px_per_m else size / 25.6)
        self.train, self.tau = train, tau
        self.rng = random.Random(seed)
        # plans with a stair core are rare (~1.5 %): repeat them when training
        self.index = list(range(len(self.plans)))
        if train and stair_repeat > 1:
            stairs = [i for i, p in enumerate(self.plans) if any(t == "stair" for t, _ in p["rooms"])]
            self.index += stairs * (stair_repeat - 1)

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        rng = self.rng if self.train else random.Random(i)
        return example(self.plans[self.index[i]], self.canvas, rng, self.train, self.tau)
