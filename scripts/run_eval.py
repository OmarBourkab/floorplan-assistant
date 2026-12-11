"""Evaluation on the held-out TEST split (Sections 8-10). CPU-runnable parts:

  E1  vectorizer accuracy on ground-truth plans        (S7, H4: IoU >= 0.85, zero gaps)
  E2  rule-engine mutation testing                      (S7, H4: detection >= 95% per type)
  E3  flag rate of unmodified dataset plans             (Section 3.2.6, reported, not an error rate)
  E4  closed loop vs single batch with generator G      (S1/S6, H3: validated within K=3 for >= 90%)
  E5  parser: template briefs + hand-written briefs     (S4, S1.1: 100% schema-valid, field accuracy)
  E6  export validity + latency                         (S8, H5)
  E7  homes with 2-3 storeys: building loop, vertical alignment, exports

    python scripts/run_eval.py --n 300 --generator procedural   # B0 (this machine)
    python scripts/run_eval.py --n 300 --generator diffusion    # B3/B4 after training (GPU)
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
import time
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpa.config import config_hash, load_config, seed_everything  # noqa: E402
from fpa.export.exporters import check_exports, export_dxf, export_ifc, export_mesh  # noqa: E402
from fpa.geometry.rules import room_width, validate  # noqa: E402
from fpa.geometry.vectorize import VecParams, vectorize  # noqa: E402
from fpa.building import run_building  # noqa: E402
from fpa.loop import compliance, run_loop  # noqa: E402
from fpa.palette import ROOM_IDX  # noqa: E402
from fpa.parser.parse import parse  # noqa: E402
from fpa.preprocessing.rasterize import Canvas, render_plan  # noqa: E402
from fpa.preprocessing.store import iter_plans  # noqa: E402
from fpa.schema import VOpening  # noqa: E402
from fpa.threed.extrude import extrude  # noqa: E402


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    if x.size == 0:
        return [None, None]
    r = np.random.default_rng(seed)
    m = [r.choice(x, x.size).mean() for _ in range(n)]
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def iou_room_classes(lab, plan, cv):
    from fpa.geometry.vectorize import rasterize_vector

    vl = rasterize_vector(plan, cv)
    m = np.isin(lab, ROOM_IDX)
    ious = []
    for c in ROOM_IDX:
        a, b = (lab == c) & m, (vl == c) & m
        if a.any() or b.any():
            ious.append((a & b).sum() / (a | b).sum())
    return float(np.mean(ious))


# ------------------------------------------------------------- mutations ---
def mutations(plan, rules, rng):
    """Inject one violation of each type into a valid plan; return
    (type, mutated plan) for the mutations whose expected outcome is known."""
    out = []
    hab = [r for r in plan.rooms if r.type in ("bedroom", "living")]
    if hab:  # 1. shrink a room below its minimum area
        r = rng.choice(hab)
        p = plan.model_copy(deep=True)
        rr = next(x for x in p.rooms if x.id == r.id)
        poly = Polygon(rr.polygon)
        c = poly.representative_point()
        side = (0.8 * rules["min_area_habitable_m2"]) ** 0.5
        sq = [(c.x - side / 2, c.y - side / 2), (c.x + side / 2, c.y - side / 2), (c.x + side / 2, c.y + side / 2), (c.x - side / 2, c.y + side / 2)]
        rr.polygon, rr.area = sq, round(side * side, 3)
        out.append(("room_area", p))
    # 2. remove the interior bearing walls around the largest room -> excessive span
    big = max(plan.rooms, key=lambda r: r.area)
    poly_big = Polygon(big.polygon)
    p = plan.model_copy(deep=True)
    p.walls = [w for w in p.walls if w.exterior or not w.bearing]
    from shapely.ops import polygonize, unary_union
    from shapely.geometry import LineString
    fp = Polygon(p.footprint)
    regions = [g for g in polygonize(unary_union([LineString([w.a, w.b]) for w in p.walls if w.bearing]))]
    import shapely
    diam = max((2 * shapely.maximum_inscribed_circle(g, 0.02).length for g in regions), default=0)
    if diam > rules["max_span_m"] + 0.2:  # expectation computed with a different algorithm than the rule engine
        out.append(("span", p))
    # 3. delete the doors of a non-entrance room -> isolated room
    cand = [r for r in plan.rooms if r.id != plan.entrance_room and r.type != "balcony"]
    if cand:
        r = rng.choice(cand)
        p = plan.model_copy(deep=True)
        p.openings = [o for o in p.openings if not (o.type in ("door", "open") and r.id in o.rooms)]
        out.append(("egress", p))
    # 4. open a junction: cut 0.6 m off the end of a long interior wall
    longw = [i for i, w in enumerate(plan.walls) if not w.exterior and Polygon([w.a, w.b, w.a]).length / 2 >= 2.6]
    if longw:
        i = rng.choice(longw)
        p = plan.model_copy(deep=True)
        w = p.walls[i]
        (x0, y0), (x1, y1) = w.a, w.b
        L = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        cut = 0.6 / L
        w.b = (x1 - (x1 - x0) * cut, y1 - (y1 - y0) * cut)
        # keep only this piece on its line so that the cut end is free
        others = [o for j, o in enumerate(p.walls) if j != i and not o.exterior]
        def colinear(o):
            return (abs(o.a[0] - o.b[0]) < 1e-6 and abs(w.a[0] - w.b[0]) < 1e-6 and abs(o.a[0] - w.a[0]) < 1e-3) or \
                   (abs(o.a[1] - o.b[1]) < 1e-6 and abs(w.a[1] - w.b[1]) < 1e-6 and abs(o.a[1] - w.a[1]) < 1e-3)
        p.walls = [p.walls[i]] + [o for o in p.walls if o.exterior] + [o for o in others if not colinear(o) and
                   min(Polygon([o.a, o.b, o.a]).distance(Polygon([w.b, w.b, w.b])), 9) > 0.4]
        out.append(("load_path", p))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/plans.jsonl")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--generator", default="procedural")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--n_briefs", type=int, default=150, help="briefs for the closed-loop test E4 (at most --n)")
    ap.add_argument("--n_storeys", type=int, default=40, help="synthetic 2-3 storey briefs for E7")
    ap.add_argument("--skip_storeys", action="store_true", help="skip E7 (homes with storeys)")
    a = ap.parse_args()
    cfg = load_config(a.config, {"generator": {"backend": a.generator}})
    seed_everything(42)
    rng = random.Random(42)
    cv = Canvas(cfg["raster"]["size"], cfg["raster"]["px_per_m"])
    vp = VecParams.from_cfg(cfg)
    rules = cfg["rules"]
    R = {"config_hash": config_hash(cfg), "generator": a.generator, "n_test_plans": a.n, "split": "test"}
    plans = list(iter_plans(a.data, split="test", limit=a.n))
    t0 = time.time()

    # E1 + E3 ---------------------------------------------------------------
    ious, vt, flagged, by_rule, feasible, gt_vectors = [], [], 0, {}, [], []
    gaps = 0
    for p in plans:
        lab = render_plan(p, cv)
        ts = time.time()
        v = vectorize(lab, cv, vp)
        vt.append(time.time() - ts)
        ious.append(iou_room_classes(lab, v, cv))
        rep = validate(v, rules)
        gaps += sum(1 for x in rep.violations if x.rule == "load_path" and "gap" in x.message and (x.measured or 0) < 0.5)
        if rep.valid:
            feasible.append(p)
            gt_vectors.append(v)
        else:
            flagged += 1
        for r in {x.rule for x in rep.violations}:
            by_rule[r] = by_rule.get(r, 0) + 1
    R["E1_vectorizer"] = {"mean_iou": round(float(np.mean(ious)), 4), "iou_ci95": boot_ci(ious), "min_iou": round(float(np.min(ious)), 4),
                          "share_iou_ge_0.85": round(float(np.mean(np.array(ious) >= 0.85)), 4),
                          "short_junction_gaps_lt_0.5m": gaps, "median_ms": round(1000 * st.median(vt), 1)}
    R["E3_flag_rate_dataset_plans"] = {"flagged_share": round(flagged / len(plans), 4), "by_rule_share": {k: round(v / len(plans), 4) for k, v in sorted(by_rule.items())},
                                        "feasible_plans": len(feasible)}
    print("E1/E3", R["E1_vectorizer"], R["E3_flag_rate_dataset_plans"], f"{time.time() - t0:.0f}s", flush=True)

    # E4 closed loop vs single batch ---------------------------------------
    from fpa.api.service import make_generator

    gen = make_generator(cfg)
    briefs = [(p["briefs"][0], p["id"], p in feasible) for p in plans[: min(len(plans), a.n_briefs)]]
    res = {"loop": [], "single": []}
    validated_plans = []
    t4 = time.time()
    for bi, (brief, pid, feas) in enumerate(briefs):
        if bi and bi % 5 == 0:
            ok = sum(x["ok"] for x in res["loop"])
            print(f"  E4 {bi}/{len(briefs)} briefs, {ok} validated so far, {time.time() - t4:.0f}s", flush=True)
        spec = parse(brief)
        for mode in ("single", "loop"):
            r = run_loop(spec, gen, cfg, seed=pid, loop=(mode == "loop")) if spec.storeys == 1 else None
            if r is None:  # a brief that asks for storeys goes through the building loop
                b = run_building(spec, gen, cfg, seed=pid, loop=(mode == "loop")).candidates[0]
                res[mode].append({"ok": b.valid, "cycles": max(c.cycle for c in b.floors), "feasible": feas,
                                  **{k: b.metrics.get(k) for k in ("m_room", "m_adj", "area_dev")},
                                  "batch_s": 0.0, "total_s": 0.0})
                continue
            c = r.validated[0] if r.ok else r.best_failing
            res[mode].append({"ok": r.ok, "cycles": r.cycles_used, "feasible": feas, **{k: c.metrics.get(k) for k in ("m_room", "m_adj", "area_dev")},
                              "batch_s": st.median(r.timings["batches_s"]), "total_s": r.timings["total_s"]})
            if mode == "loop" and r.ok:
                validated_plans.append(c.plan)
    def summ(rows):
        ok = [x["ok"] for x in rows]
        val = [x for x in rows if x["ok"]]
        return {"validated_share": round(float(np.mean(ok)), 4), "validated_ci95": boot_ci(ok),
                "room_count_compliance": round(float(np.mean([x["m_room"] == 1.0 for x in val])), 4) if val else None,
                "adjacency_compliance": round(float(np.mean([x["m_adj"] for x in val])), 4) if val else None,
                "area_within_10pct": round(float(np.mean([x["area_dev"] <= 0.10 for x in val])), 4) if val else None,
                "median_batch_s": round(st.median([x["batch_s"] for x in rows]), 3),
                "median_total_s": round(st.median([x["total_s"] for x in rows]), 3),
                "max_total_s": round(max(x["total_s"] for x in rows), 3),
                "mean_cycles_when_validated": round(float(np.mean([x["cycles"] for x in val])), 3) if val else None}
    R["E4_closed_loop"] = {"n_briefs": len(briefs), "single_batch_B3_like": summ(res["single"]), "closed_loop_B4_like": summ(res["loop"]),
                           "feasible_briefs_only": {"n": sum(f for _, _, f in briefs),
                                                    "loop_validated_share": round(float(np.mean([x["ok"] for x in res["loop"] if x["feasible"]])), 4) if any(f for _, _, f in briefs) else None},
                           "every_forwarded_plan_valid": all(validate(v, rules).valid for v in validated_plans)}
    print("E4", json.dumps(R["E4_closed_loop"]), f"{time.time() - t0:.0f}s", flush=True)

    # E2 mutation testing on valid plans (dataset plans that pass + loop outputs)
    base = gt_vectors + validated_plans
    det: dict[str, list[bool]] = {}
    mrng = random.Random(7)
    for v in base:
        for kind, mp in mutations(v, rules, mrng):
            rep = validate(mp, rules)
            det.setdefault(kind, []).append(any(x.rule == kind or (kind == "room_area" and x.rule == "room_width") for x in rep.violations))
    R["E2_mutation_detection"] = {k: {"n": len(v), "detection_rate": round(float(np.mean(v)), 4)} for k, v in sorted(det.items())}
    print("E2", R["E2_mutation_detection"], flush=True)

    # E5 parser --------------------------------------------------------------
    acc = {"schema_valid": [], "counts_exact": [], "entrance": [], "area_1pct": []}
    for p in plans:
        want = p["spec"]
        for b in p["briefs"]:
            try:
                s = parse(b)
                acc["schema_valid"].append(True)
            except Exception:
                acc["schema_valid"].append(False)
                continue
            # the stair core is implied by the storeys, never asked for as a room
            wc = {k: v for k, v in want.counts().items() if k not in ("circulation", "stair")}
            sc = {k: v for k, v in s.counts().items() if k not in ("circulation", "stair")}
            acc["counts_exact"].append(wc == sc)
            acc["entrance"].append(s.entrance == want.entrance)
            acc["area_1pct"].append(abs(s.total_area - round(want.total_area)) <= 0.01 * want.total_area + 1)
    ff = json.load(open(Path(__file__).resolve().parents[1] / "tests" / "data" / "free_form_briefs.json", encoding="utf-8"))
    ff_ok = []
    for it in ff:
        s = parse(it["brief"])
        c = s.counts()
        ff_ok.append(all(c.get(k, 0) == v for k, v in it["counts"].items()) and s.entrance == it["entrance"] and abs(s.total_area - it["area"]) <= 0.05 * it["area"])
    R["E5_parser_rules_backend"] = {"template_briefs": len(acc["schema_valid"]), **{k: round(float(np.mean(v)), 4) for k, v in acc.items()},
                                    "free_form_briefs": len(ff), "free_form_fully_correct": round(float(np.mean(ff_ok)), 4)}
    print("E5", R["E5_parser_rules_backend"], flush=True)

    # E6 exports -------------------------------------------------------------
    out = Path(a.out)
    (out / "exports").mkdir(parents=True, exist_ok=True)
    ex = []
    for i, v in enumerate(validated_plans[:20]):
        ts = time.time()
        m = extrude(v, rules)
        paths = {"obj": export_mesh(m, out / "exports" / f"p{i}.obj"), "dxf": export_dxf(v, out / "exports" / f"p{i}.dxf"),
                 "ifc": export_ifc(v, out / "exports" / f"p{i}.ifc", rules)}
        chk = check_exports(paths)
        chk["s"] = time.time() - ts
        ex.append(chk)
    R["E6_exports"] = {"n": len(ex), "dxf_zero_audit_errors": round(float(np.mean([e["dxf_errors"] == 0 for e in ex])), 4) if ex else None,
                       "obj_valid": round(float(np.mean([e["obj_ok"] for e in ex])), 4) if ex else None,
                       "ifc_parses": round(float(np.mean([e["ifc_ok"] for e in ex])), 4) if ex else None,
                       "median_3d_export_s": round(st.median([e["s"] for e in ex]), 3) if ex else None}
    print("E6", R["E6_exports"], flush=True)

    # E7 homes with storeys -------------------------------------------------
    if a.skip_storeys:
        R["E7_storeys"] = "skipped (--skip_storeys)"
        R["seconds"] = round(time.time() - t0, 1)
        out.mkdir(parents=True, exist_ok=True)
        (out / f"eval_{a.generator}.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
        print(f"wrote {out / f'eval_{a.generator}.json'} (E7 skipped)")
        return
    from fpa.geometry.rules import lower_supports, stair_of, supported_share
    from fpa.parser.briefgen import target_from_spec, write_brief
    from fpa.threed.extrude import extrude_building
    from shapely.geometry import LineString

    brng = random.Random(11)
    sb = []
    for i, p in enumerate(plans[: a.n_storeys]):
        t = target_from_spec(p["spec"], brng, storeys=2 + i % 2)
        t.storeys = 2 + i % 2
        sb.append((write_brief(t, brng, "train", noise=False), t.storeys, p["id"]))
    hand = json.loads((Path(__file__).resolve().parents[1] / "tests" / "data" / "free_form_briefs_storeys.json").read_text(encoding="utf-8"))
    sb += [(h["brief"], h["storeys"], 900 + j) for j, h in enumerate(hand) if h["storeys"] > 1]
    rows = {"loop": [], "single": []}
    ex7 = []
    t7 = time.time()
    for bi, (brief, n_st, sd) in enumerate(sb):
        if bi and bi % 3 == 0:
            print(f"  E7 {bi}/{len(sb)} homes, {time.time() - t7:.0f}s", flush=True)
        spec = parse(brief)
        for mode in ("single", "loop"):
            ts = time.time()
            b = run_building(spec, gen, cfg, seed=sd, loop=(mode == "loop")).candidates[0]
            row = {"ok": b.valid, "storeys_parsed": spec.storeys == n_st, "s": time.time() - ts,
                   "floors_valid": sum(c.report.valid for c in b.floors) / spec.storeys}
            if b.valid:
                ious, sup = [], []
                for k in range(1, len(b.plans)):
                    up, lo = b.plans[k], b.plans[k - 1]
                    A, B = Polygon(stair_of(up).polygon), Polygon(stair_of(lo).polygon)
                    ious.append(A.intersection(B).area / A.union(B).area)
                    S = lower_supports(lo)
                    sup += [supported_share(LineString([w.a, w.b]), S, rules["snap_tol_m"] + 0.11) >= rules["vertical_support_share"]
                            for w in up.walls if w.bearing and not w.exterior]
                row.update(stair_iou_min=min(ious), bearing_supported=float(np.mean(sup)) if sup else 1.0, **{k: b.metrics.get(k) for k in ("m_room", "m_adj", "area_dev")})
                if mode == "loop" and len(ex7) < 10:
                    d = out / "exports" / f"b{len(ex7)}"
                    d.mkdir(parents=True, exist_ok=True)
                    paths = {"obj": export_mesh(extrude_building(b.plans, rules), d / "b.obj"), "dxf": export_dxf(b.plans, d / "b.dxf"),
                             "ifc": export_ifc(b.plans, d / "b.ifc", rules)}
                    chk = check_exports(paths)
                    ex7.append(chk["ifc_ok"] and chk["ifc_storeys"] == spec.storeys and chk["dxf_errors"] == 0 and chk["obj_ok"])
            rows[mode].append(row)
    def summ7(rs):
        val = [x for x in rs if x["ok"]]
        return {"validated_share": round(float(np.mean([x["ok"] for x in rs])), 4), "validated_ci95": boot_ci([x["ok"] for x in rs]),
                "floors_validated_share": round(float(np.mean([x["floors_valid"] for x in rs])), 4),
                "stair_iou_min": round(min(x["stair_iou_min"] for x in val), 3) if val else None,
                "upper_bearing_walls_supported": round(float(np.mean([x["bearing_supported"] for x in val])), 4) if val else None,
                "room_count_compliance": round(float(np.mean([x["m_room"] == 1.0 for x in val])), 4) if val else None,
                "area_within_10pct": round(float(np.mean([x["area_dev"] <= 0.10 for x in val])), 4) if val else None,
                "median_total_s": round(st.median([x["s"] for x in rs]), 3)}
    R["E7_storeys"] = {"n_briefs": len(sb), "hand_written": sum(1 for h in hand if h["storeys"] > 1),
                       "storeys_parsed_correctly": round(float(np.mean([x["storeys_parsed"] for x in rows["loop"]])), 4),
                       "single_batch": summ7(rows["single"]), "closed_loop": summ7(rows["loop"]),
                       "exports_valid": round(float(np.mean(ex7)), 4) if ex7 else None, "exports_checked": len(ex7)}
    print("E7", json.dumps(R["E7_storeys"]), flush=True)
    R["seconds"] = round(time.time() - t0, 1)
    (out / f"eval_{a.generator}.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
    print(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
