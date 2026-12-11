"""Closed generation-validation loop (WBS 6.1, Figure 4, Section 5.2).

Step 1 parse -> 2 layout prior + c(s) -> 3 sample N, snap, vectorize ->
4 rule engine -> 5 rank validated by S(P, s) (Eq. 8) -> 6 guided update of
the conditioning input from the violations of the candidate with the lowest
severity-weighted count W(P) (Eq. 7, Table 17) -> 7 after K cycles return the
best candidate marked "not validated". Only validated plans are forwarded to
the 3D module (requirement S2.7, by construction).
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import Polygon

from fpa.generator.conditioning import Conditioning, layout_prior, place_stair
from fpa.geometry.rules import validate, vectorization_failure
from fpa.geometry.vectorize import VecParams, VectorizationError, vectorize
from fpa.parser.parse import default_boundary
from fpa.preprocessing.rasterize import Canvas
from fpa.schema import RoomReq, Spec, ValidationReport, VectorPlan


# ---------------------------------------------------------------- metrics ---
def plan_adjacency(plan: VectorPlan) -> set[tuple[str, str]]:
    polys = {r.id: Polygon(r.polygon) for r in plan.rooms}
    ids = list(polys)
    out = set()
    for i, a in enumerate(ids):
        for b in ids[i + 1:]:
            if polys[a].buffer(0.05).intersection(polys[b].buffer(0.05)).area / 0.1 >= 0.8:
                out.add((a, b))
    return out


def compliance(plan: VectorPlan, spec: Spec, weights=(0.4, 0.4, 0.2)) -> dict:
    """m_room, m_adj, area deviation and S(P, s) of Equation (8).
    Rooms of P are matched to required rooms by type (ids differ)."""
    want = {t: n for t, n in spec.counts().items() if t != "circulation"}
    have: dict[str, int] = {}
    for r in plan.rooms:
        if r.type != "circulation":
            have[r.type] = have.get(r.type, 0) + 1
    m_room = float(np.mean([have.get(t, 0) == n for t, n in want.items()])) if want else 1.0
    types_p = {r.id: r.type for r in plan.rooms}
    edges_p = [tuple(sorted((types_p[a], types_p[b]))) for a, b in plan_adjacency(plan)]
    req = [tuple(sorted((spec.room(a).type, spec.room(b).type))) for a, b in spec.adjacency]
    pool = list(edges_p)
    hit = 0
    for e in req:
        if e in pool:
            pool.remove(e)
            hit += 1
    m_adj = hit / len(req) if req else 1.0
    area = sum(r.area for r in plan.rooms if r.type != "balcony")
    target = sum(r.target_area for r in spec.rooms if r.type != "balcony")
    dev = abs(area - target) / target if target else 0.0
    a, b, g = weights
    score = a * m_room + b * m_adj + g * (1 - min(1.0, dev))
    return {"m_room": round(m_room, 4), "m_adj": round(m_adj, 4), "area_dev": round(dev, 4),
            "area_m2": round(area, 2), "score": round(score, 4)}


# ------------------------------------------------------------- directives ---
def apply_directives(cond: Conditioning, report: ValidationReport, rules: dict, rng: np.random.Generator) -> Conditioning:
    """Table 17: violations -> update of the conditioning input. The trained
    models are never changed."""
    c = copy.deepcopy(cond)
    spec = c.spec
    rooms = {r.id: r for r in spec.rooms}
    mins = {"living": rules["min_area_habitable_m2"], "bedroom": rules["min_area_habitable_m2"],
            "kitchen": rules["min_area_kitchen_m2"], "bathroom": rules["min_area_bathroom_m2"]}
    reseed = False
    span_done = False  # one depth update per cycle, from the first (largest) span
    by_type: dict[str, list[RoomReq]] = {}
    for r in spec.rooms:
        by_type.setdefault(r.type, []).append(r)
    for v in report.violations:
        if v.rule in ("room_area", "room_width") and v.room_type in by_type:
            # vector ids do not match spec ids: enlarge the smallest room of that type
            r = min(by_type[v.room_type], key=lambda q: q.target_area)
            floor = mins.get(r.type, 4.0) * (1.6 if v.rule == "room_width" else 1.25)
            r.target_area = round(max(r.target_area * 1.2, floor), 2)
            if v.rule == "room_width":
                c.repulsion *= 1.2
            c.history.append(f"enlarge {r.id} -> {r.target_area} m2 ({v.rule})")
        elif v.rule == "span" and not span_done and c.locked:
            # upper floor: the footprint is fixed by the floor below; spread
            # the seeds and resample so a wall falls inside the long span
            span_done = True
            c.repulsion *= 1.15
            reseed = True
            c.history.append(f"span on upper floor {c.level}: footprint fixed, resample with spread seeds ({v.measured} m)")
        elif v.rule == "span" and not span_done:
            span_done = True
            # shorten the footprint across the entrance axis, lengthen it along
            # (area kept); acts on the boundary, so every generator sees it
            f = float(np.clip(0.95 * rules["max_span_m"] / max(v.measured or 1.0, 1e-3), 0.6, 0.85))
            bx = Polygon(c.boundary).bounds
            w, h = bx[2] - bx[0], bx[3] - bx[1]
            if spec.entrance in "NS":
                w, h = w * f, h / f
            else:
                w, h = w / f, h * f
            if max(w, h) / min(w, h) <= 4.0:
                c.boundary = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
                c.history.append(f"span: reduce footprint depth x{f:.2f} (span {v.measured} m)")
            else:
                c.history.append(f"span: footprint already elongated, split the over-spanning room ({v.measured} m)")
        elif v.rule in ("load_path", "vectorization") and c.locked:
            reseed = True
            c.history.append(f"resample with new seed ({v.rule}, floor {c.level})")
        elif v.rule in ("load_path", "vectorization"):
            reseed = True
            c.rect_footprint = True
            c.history.append(f"resample with new seed + rectangular footprint ({v.rule})")
        elif v.rule == "vertical":
            reseed = True
            c.history.append(f"resample with new seed (vertical: {v.message[:60]})")
        elif v.rule == "egress" and v.room_type:
            hub = next((r.id for r in spec.rooms if r.type == "circulation"), next((r.id for r in spec.rooms if r.type == "living"), None))
            iso = by_type.get(v.room_type, [None])[0]
            if hub and iso and hub != iso.id and (hub, iso.id) not in spec.adjacency:
                spec.adjacency.append((hub, iso.id))
                c.history.append(f"add adjacency {hub}-{iso.id} (egress)")
            reseed = True
        elif v.rule == "egress":
            reseed = True
    spec.total_area = round(sum(r.target_area for r in spec.rooms), 2)
    if (c.rect_footprint or reseed) and not c.locked:
        bx = Polygon(c.boundary).bounds
        w, h = bx[2] - bx[0], bx[3] - bx[1]
        scale = np.sqrt(spec.built_area() * 1.12 / (w * h))
        c.boundary = [(-w * scale / 2, -h * scale / 2), (w * scale / 2, -h * scale / 2), (w * scale / 2, h * scale / 2), (-w * scale / 2, h * scale / 2)]
    c.spec = Spec.model_validate(spec.model_dump())
    if c.stair and not c.locked and c.boundary != cond.boundary:
        # ground floor of a multi-storey home: the stair moves with the footprint
        c.stair = place_stair(c.boundary, c.spec.entrance, seed=int(rng.integers(1e6)), **_stair_dims(c.stair))
    c.seeds = layout_prior(c.spec, c.boundary, seed=int(rng.integers(1e6)), repulsion=c.repulsion, stair=c.stair)
    return c


def _stair_dims(stair) -> dict:
    x0, y0, x1, y1 = Polygon(stair).bounds
    a, b = sorted((x1 - x0, y1 - y0))
    return {"width": round(a, 3), "length": round(b, 3)}


# ------------------------------------------------------------------ runner ---
@dataclass
class Candidate:
    label: np.ndarray
    plan: VectorPlan | None
    report: ValidationReport
    metrics: dict
    cycle: int
    seed: int
    boundary: list | None = None  # conditioning footprint it was sampled with
    stair: list | None = None  # conditioning stair core (None: placed by the generator)


@dataclass
class LoopResult:
    spec: Spec
    validated: list[Candidate]
    best_failing: Candidate | None
    cycles_used: int
    n_sampled: int
    history: list[str] = field(default_factory=list)
    timings: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return bool(self.validated)


def _dedupe(cands: list[Candidate], thr: float = 0.95) -> list[Candidate]:
    out: list[Candidate] = []
    for c in cands:
        if all((c.label == o.label).mean() < thr for o in out):
            out.append(c)
    return out


def run_loop(spec: Spec, generator, cfg: dict, seed: int = 0, log=None, loop: bool = True,
             boundary=None, stair=None, ctx=None, multi: bool = False) -> LoopResult:
    """Run Figure 4 for one specification (one storey). loop=False gives
    configuration B3 (one batch, no regeneration).

    Multi-storey homes (fpa/building.py) call it once per storey:
    multi=True adds the vertical check; `stair` is the stair core of the
    ground floor; `ctx` (FloorContext) fixes the footprint, stair core and
    wall hints of an upper floor from the floor below."""
    t_start = time.time()
    rules = cfg["rules"]
    N, K = cfg["loop"]["n_candidates"], cfg["loop"]["max_cycles"] if loop else 0
    weights = tuple(cfg["loop"]["score_weights"])
    canvas = Canvas(cfg["raster"]["size"], cfg["raster"]["px_per_m"])
    vp = VecParams.from_cfg(cfg)
    rng = np.random.default_rng(seed)
    lower, level = None, 0
    if ctx is not None:
        boundary, stair, lower, level = ctx.footprint, ctx.stair, ctx.lower, ctx.level
    boundary = boundary or spec.boundary or default_boundary(spec, seed)
    cond = Conditioning(spec=spec, boundary=boundary, stair=stair, level=level,
                        hints=list(ctx.hints) if ctx is not None else [], entrance_mark=level == 0)
    cond.seeds = layout_prior(spec, boundary, seed=seed, stair=stair)
    all_cands: list[Candidate] = []
    timings = {"batches_s": []}
    n_sampled = 0
    for cycle in range(K + 1):
        tb = time.time()
        seeds = [int(x) for x in rng.integers(0, 2**31 - 1, N)]
        labels = generator.sample(cond, canvas, N, seeds)
        n_sampled += len(labels)
        batch = []
        for lab, sd in zip(labels, seeds):
            try:
                plan = vectorize(lab, canvas, vp)
                if level > 0:
                    from fpa.building import prepare_upper

                    plan = prepare_upper(plan, lower, rules)
                rep = validate(plan, rules, multi=multi, lower=lower, level=level if multi else None)
                met = compliance(plan, cond.spec, weights)
            except VectorizationError as e:
                plan, rep, met = None, vectorization_failure(str(e), level if multi else None), {"score": 0.0}
            batch.append(Candidate(lab, plan, rep, met, cycle, sd, list(cond.boundary), cond.stair))
        timings["batches_s"].append(round(time.time() - tb, 3))
        all_cands += batch
        valid = [c for c in batch if c.report.valid]
        if log:
            log(f"cycle {cycle}: {len(valid)}/{len(batch)} validated")
        if valid:
            valid = _dedupe(sorted(valid, key=lambda c: -c.metrics["score"]))
            timings["total_s"] = round(time.time() - t_start, 3)
            return LoopResult(cond.spec, valid, None, cycle, n_sampled, cond.history, timings)
        if cycle == K:
            break
        worst_first = min(batch, key=lambda c: (c.report.weighted_count, -c.metrics.get("score", 0)))
        cond = apply_directives(cond, worst_first.report, rules, rng)
        if log:
            log("directives: " + "; ".join(cond.history[-3:]))
    best = min(all_cands, key=lambda c: (c.report.weighted_count, -c.metrics.get("score", 0)))
    timings["total_s"] = round(time.time() - t_start, 3)
    return LoopResult(cond.spec, [], best, K, n_sampled, cond.history, timings)
