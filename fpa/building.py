"""Multi-storey homes (1-3 storeys): stacked floors that share one footprint,
one stair core and a continuous vertical load path.

The generator (diffusion or procedural) still works on one storey at a time,
inside the same closed loop (fpa/loop.py). This module chains the storeys:

1. Ground floor: the stair core is placed next to the entrance hall
   (conditioning.place_stair; the procedural generator places its own) and the
   storey is generated and validated with the vertical check (it must contain
   a stair core).
2. Floor k > 0: generated on top of the validated floor k-1. Its conditioning
   gets the same footprint, the same stair core and the bearing walls of the
   floor below as wall hints; there is no entrance mark, the stair is the
   access (egress is checked from the stair).
3. After vectorization, upper-floor walls that do not stand on a wall below
   become light partitions (stack_designate); the span check then shows
   whether the floor still works with the walls that are carried. The vertical
   check (rules.check_vertical) verifies stair alignment, footprint overhang
   and that every remaining bearing wall is supported.

Several buildings are grown from the best validated ground floors; a building
is validated when every storey is.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import LineString, Polygon

from fpa.generator.conditioning import place_stair
from fpa.geometry.rules import lower_supports, stair_of, supported_share, validate
from fpa.geometry.vectorize import VecParams, redesignate
from fpa.loop import Candidate, LoopResult, compliance, run_loop
from fpa.parser.parse import default_boundary
from fpa.schema import Spec, ValidationReport, VectorPlan

FLOOR_NAMES = ["Ground floor", "First floor", "Second floor"]


# ------------------------------------------------------------------ floors ---
@dataclass
class FloorContext:
    """What an upper floor inherits from the floor below."""

    level: int
    footprint: list[tuple[float, float]]
    stair: list[tuple[float, float]] | None
    hints: list[tuple[float, float, float, float]]
    lower: VectorPlan


def floor_context(lower: Candidate | VectorPlan, level: int) -> FloorContext:
    """The upper floor reuses the conditioning footprint and stair core of the
    floor below (re-drawing the vectorized outline would grow the footprint by
    a few pixels per storey); the vectorized plan gives the stair when the
    generator placed it itself, and the bearing walls."""
    plan = lower.plan if isinstance(lower, Candidate) else lower
    boundary = getattr(lower, "boundary", None) or list(plan.footprint)
    stair = getattr(lower, "stair", None)
    st = stair_of(plan)
    if stair is None and st is not None:  # orthogonal bounding box of the stair core below
        x0, y0, x1, y1 = Polygon(st.polygon).bounds
        stair = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    hints = [(*w.a, *w.b) for w in plan.walls if w.bearing and not w.exterior]
    return FloorContext(level=level, footprint=list(boundary), stair=stair, hints=hints, lower=plan)


def stack_designate(plan: VectorPlan, lower: VectorPlan, rules: dict) -> tuple[VectorPlan, int]:
    """Upper-floor interior walls that are not carried by a wall of the floor
    below (>= vertical_support_share of their length) become light partitions.
    Returns the plan and the number of walls changed."""
    sup = lower_supports(lower)
    tol = rules["snap_tol_m"] + 0.11
    need = rules.get("vertical_support_share", 0.9)
    t_part = rules["wall_thickness_m"]["partition"]
    walls, n = [], 0
    for w in plan.walls:
        if w.bearing and not w.exterior and supported_share(LineString([w.a, w.b]), sup, tol) < need:
            w = w.model_copy(update={"bearing": False, "thickness": t_part})
            n += 1
        walls.append(w)
    return plan.model_copy(update={"walls": walls}), n


def prepare_upper(plan: VectorPlan, lower: VectorPlan, rules: dict) -> VectorPlan:
    """Upper floor after vectorization: access from the stair, walls carried
    by the floor below stay bearing, the others become partitions."""
    st = stair_of(plan)
    plan = plan.model_copy(update={"entrance_room": st.id if st is not None else None})
    return stack_designate(plan, lower, rules)[0]


def recompute_rooms(plan: VectorPlan, half_wall: float = 0.11) -> VectorPlan:
    """Clear areas from the room polygons (after an edit)."""
    rooms = []
    for r in plan.rooms:
        poly = Polygon(r.polygon).buffer(0)
        clear = poly.buffer(-half_wall, join_style=2)
        rooms.append(r.model_copy(update={"area": round(float(max(clear.area, 0.0)), 3)}))
    return plan.model_copy(update={"rooms": rooms})


# --------------------------------------------------------------- buildings ---
@dataclass
class BuildingCandidate:
    floors: list[Candidate]  # index = storey
    storeys: int = 1

    @property
    def complete(self) -> bool:
        return len(self.floors) == self.storeys

    @property
    def valid(self) -> bool:
        return self.complete and all(c.report.valid for c in self.floors)

    @property
    def report(self) -> ValidationReport:
        return merge_reports([c.report for c in self.floors], self.storeys, self.complete)

    @property
    def metrics(self) -> dict:
        return merge_metrics([c.metrics for c in self.floors])

    @property
    def plans(self) -> list[VectorPlan | None]:
        return [c.plan for c in self.floors]


def merge_reports(reports: list[ValidationReport], storeys: int = 1, complete: bool = True) -> ValidationReport:
    if len(reports) == 1 and storeys == 1:
        return reports[0]
    vs = [v for r in reports for v in r.violations]
    met = {"storeys": storeys, "floors_generated": len(reports),
           "total_area_m2": round(sum(r.metrics.get("total_area_m2", 0) for r in reports), 2),
           "n_rooms": sum(r.metrics.get("n_rooms", 0) for r in reports)}
    if not complete:
        met["note"] = f"stopped after {len(reports)} of {storeys} floors: a floor did not pass, the floors above depend on it"
    return ValidationReport(valid=complete and all(r.valid for r in reports), violations=vs, metrics=met)


def merge_metrics(ms: list[dict]) -> dict:
    if len(ms) == 1:
        return ms[0]
    keys = ("m_room", "m_adj", "area_dev", "score")
    out = {k: round(float(np.mean([m.get(k, 0.0) for m in ms])), 4) for k in keys}
    out["area_m2"] = round(sum(m.get("area_m2", 0.0) for m in ms), 2)
    out["floors"] = ms
    return out


@dataclass
class BuildingResult:
    spec: Spec
    candidates: list[BuildingCandidate]
    n_sampled: int
    cycles_used: int
    history: list[str] = field(default_factory=list)
    timings: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return any(c.valid for c in self.candidates)


def _single(res: LoopResult) -> BuildingResult:
    cands = [BuildingCandidate([c]) for c in res.validated] or [BuildingCandidate([res.best_failing])]
    return BuildingResult(res.spec, cands, res.n_sampled, res.cycles_used, res.history, res.timings)


def run_building(spec: Spec, generator, cfg: dict, seed: int = 0, log=None, loop: bool = True) -> BuildingResult:
    """Generate a home of spec.storeys storeys (see module docstring)."""
    if spec.storeys == 1:
        return _single(run_loop(spec, generator, cfg, seed=seed, log=log, loop=loop))
    t0 = time.time()
    S = spec.storeys
    bc = cfg.get("building", {})
    say = log or (lambda m: None)
    boundary = spec.boundary or default_boundary(spec, seed)
    stair = None
    if not getattr(generator, "places_stair", False):
        stair = place_stair(boundary, spec.entrance, seed, width=bc.get("stair_width_m", 2.3),
                            length=bc.get("stair_length_m", 2.7))
    say(f"{FLOOR_NAMES[0]}: generating ({S} storeys)")
    r0 = run_loop(spec.floor_spec(0), generator, cfg, seed=seed, log=lambda m: say(f"[{FLOOR_NAMES[0]}] {m}"),
                  loop=loop, boundary=boundary, stair=stair, multi=True)
    hist = [f"[{FLOOR_NAMES[0]}] {h}" for h in r0.history]
    n_sampled, cycles = r0.n_sampled, r0.cycles_used
    if not r0.ok:
        say(f"{FLOOR_NAMES[0]} did not pass the rules; the floors above are not generated")
        return BuildingResult(spec, [BuildingCandidate([r0.best_failing], S)], n_sampled, cycles, hist,
                              {"total_s": round(time.time() - t0, 3)})
    buildings: list[BuildingCandidate] = []
    for vi, g in enumerate(r0.validated[: max(1, cfg["loop"].get("building_variants", 2))]):
        floors = [g]
        for k in range(1, S):
            name = FLOOR_NAMES[k]
            say(f"variant {vi + 1}: {name} on top of {FLOOR_NAMES[k - 1].lower()}")
            ctx = floor_context(floors[-1], k)
            rk = run_loop(spec.floor_spec(k), generator, cfg, seed=seed + 1000 * k + 17 * vi,
                          log=lambda m, name=name: say(f"[{name}] {m}"), loop=loop, ctx=ctx, multi=True)
            n_sampled += rk.n_sampled
            cycles = max(cycles, rk.cycles_used)
            hist += [f"[{name}] {h}" for h in rk.history]
            if rk.ok:
                floors.append(rk.validated[0])
            else:
                if rk.best_failing is not None:
                    floors.append(rk.best_failing)
                break
        buildings.append(BuildingCandidate(floors, S))
    buildings.sort(key=lambda b: (not b.valid, -len([c for c in b.floors if c.report.valid]), -b.metrics.get("score", 0)))
    return BuildingResult(spec, buildings, n_sampled, cycles, hist, {"total_s": round(time.time() - t0, 3)})


# ------------------------------------------------------------------- edits ---
def validate_floors(plans: list[VectorPlan], spec: Spec | None, cfg: dict, redo_bearing: bool = True) -> dict:
    """Re-check an edited home (UI editing): clear areas and bearing walls are
    recomputed, upper floors are re-stacked on the floor below, every storey
    goes through the full rule engine. Returns per-floor plans, reports and
    compliance metrics plus the merged report."""
    rules = cfg["rules"]
    vp = VecParams.from_cfg(cfg)
    S = len(plans)
    multi = S > 1
    out_plans, reports, metrics = [], [], []
    for k, p in enumerate(plans):
        p = recompute_rooms(p, vp.half_wall_m)
        if redo_bearing:
            p = redesignate(p, vp)
        lower = out_plans[k - 1] if k > 0 else None
        if lower is not None:
            p = prepare_upper(p, lower, rules)
        rep = validate(p, rules, multi=multi, lower=lower, level=k if multi else None)
        out_plans.append(p)
        reports.append(rep)
        fs = spec.floor_spec(k) if (spec is not None and spec.storeys == S and multi) else spec
        metrics.append(compliance(p, fs, tuple(cfg["loop"]["score_weights"])) if fs is not None else {})
    return {"plans": out_plans, "reports": reports, "metrics": metrics,
            "report": merge_reports(reports, S), "metrics_merged": merge_metrics(metrics) if metrics else {}}
