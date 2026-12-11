"""Read/write processed plans (JSON lines with WKT geometry)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from shapely import wkt
from shapely.geometry import MultiLineString, Polygon

from fpa.schema import Spec


def dump_plan(plan: dict) -> dict:
    w = lambda g: wkt.dumps(g, rounding_precision=3) if g is not None and not g.is_empty else None
    return {
        "id": plan["id"],
        "split": plan.get("split"),
        "m_per_unit": round(plan["m_per_unit"], 6),
        "wall_depth_m": round(plan["wall_depth_m"], 4),
        "footprint": w(plan["footprint"]),
        "rooms": [[t, w(p)] for t, p in plan["rooms"]],
        "wall": w(plan["wall"]), "door": w(plan["door"]), "window": w(plan["window"]),
        "front_door": w(plan["front_door"]),
        "spec": plan["spec"].model_dump(mode="json"),
        "briefs": plan["briefs"],
        "hash": plan.get("hash"),
        # bearing interior walls of the vectorized plan [[x0, y0, x1, y1], ...]:
        # wall hints of the conditioning image (stacked storeys, Section 3.1.4)
        "hints": [[round(float(v), 3) for v in seg] for seg in plan.get("hints", [])],
    }


def load_plan(rec: dict) -> dict:
    r = lambda s: wkt.loads(s) if s else Polygon()
    return {
        "id": rec["id"], "split": rec["split"], "m_per_unit": rec["m_per_unit"],
        "wall_depth_m": rec["wall_depth_m"], "footprint": r(rec["footprint"]),
        "rooms": [(t, r(s)) for t, s in rec["rooms"]],
        "wall": r(rec["wall"]), "door": r(rec["door"]), "window": r(rec["window"]),
        "front_door": r(rec["front_door"]),
        "spec": Spec.model_validate(rec["spec"]), "briefs": rec["briefs"],
        "hints": MultiLineString([[(h[0], h[1]), (h[2], h[3])] for h in rec.get("hints") or []]),
    }


def iter_plans(path: str | Path, split: str | None = None, limit: int | None = None) -> Iterator[dict]:
    n = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            if split and rec["split"] != split:
                continue
            yield load_plan(rec)
            n += 1
            if limit and n >= limit:
                return
