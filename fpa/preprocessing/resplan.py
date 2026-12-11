"""Load and convert the ResPlan dataset (CC BY 4.0, github.com/m-agour/ResPlan).

ResPlan replaces RPLAN / CubiCasa5K in this implementation: both are not
downloadable from the build environment, while ResPlan is public, larger than
CubiCasa5K and provides vector walls, doors and windows (report Section 4.1).

Security: the dataset is a pickle. It is loaded with a whitelisting unpickler
that only accepts the three globals the file needs (shapely WKB loader and
numpy scalars), so a tampered file cannot execute code.
"""
from __future__ import annotations

import math
import pickle
from typing import Any

import numpy as np
from shapely import affinity
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.ops import unary_union

ALLOWED_GLOBALS = {
    ("shapely.io", "from_wkb"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy", "dtype"),
}

# ResPlan key -> reduced taxonomy
TYPE_MAP = {
    "living": "living",
    "bedroom": "bedroom",
    "kitchen": "kitchen",
    "bathroom": "bathroom",
    "balcony": "balcony",
    "storage": "storage",
}


STAIR_MIN_M2, STAIR_MAX_M2, STAIR_CONTACT = 3.5, 16.0, 0.45


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f"blocked global {module}.{name}")
        return super().find_class(module, name)


def load_resplan(path: str) -> list[dict]:
    with open(path, "rb") as f:
        return SafeUnpickler(f).load()


def _polys(g) -> list[Polygon]:
    if g is None or getattr(g, "is_empty", True):
        return []
    if isinstance(g, Polygon):
        return [g]
    if isinstance(g, MultiPolygon):
        return list(g.geoms)
    return [p for p in getattr(g, "geoms", []) if isinstance(p, Polygon)]


def orthogonality(poly) -> float:
    """Share of boundary length on axis-aligned edges."""
    tot = ok = 0.0
    for p in _polys(poly):
        for ring in [p.exterior, *p.interiors]:
            c = np.asarray(ring.coords)
            d = np.diff(c, axis=0)
            L = np.hypot(d[:, 0], d[:, 1])
            ang = np.abs(np.degrees(np.arctan2(d[:, 1], d[:, 0]))) % 90
            aligned = (ang < 3) | (ang > 87)
            tot += L.sum()
            ok += L[aligned].sum()
    return ok / tot if tot else 0.0


def convert(plan: dict) -> dict | None:
    """ResPlan record -> metric plan dict (metres, y down = south), or None if
    the plan is outside the scope of the project. Returns reason on reject."""
    inner = plan.get("inner")
    if inner is None or inner.is_empty or not plan.get("area"):
        return {"reject": "missing_inner"}
    fd = plan.get("front_door")
    if fd is None or fd.is_empty:
        return {"reject": "no_front_door"}
    # Scale calibration (FR-DATA-07): ResPlan coordinates are normalised to a
    # 256-unit canvas per plan; 'area' gives the interior area in m^2.
    m_per_unit = math.sqrt(float(plan["area"]) / inner.area)
    sc = lambda g: affinity.scale(g, m_per_unit, m_per_unit, origin=(0, 0)) if g is not None else None
    out = {"id": int(plan["id"]), "m_per_unit": m_per_unit}
    geoms = {k: sc(plan.get(k)) for k in ("inner", "wall", "door", "window", "front_door", "stair", *TYPE_MAP)}
    if orthogonality(geoms["inner"]) < 0.9:
        return {"reject": "non_orthogonal"}
    rooms = []
    for key, t in TYPE_MAP.items():
        for p in _polys(geoms.get(key)):
            if p.area >= 0.8:
                rooms.append((t, p))
    if sum(1 for t, _ in rooms if t in ("living", "bedroom")) == 0:
        return {"reject": "no_habitable_room"}
    # Stairs. ResPlan's "stair" label marks the stairwell that serves a unit
    # (next to it, often behind the front door) or outdoor entrance steps;
    # the dataset has no complete multi-storey homes. Stairwells (3.5-16 m2,
    # walled on most of their perimeter) are kept as a "stair" room and merged
    # into the footprint, so the generator learns a walled stair core next to
    # rooms. Vertical stacking itself is enforced by the conditioning and the
    # rule engine (fpa/building.py), not learned. Steps and slivers are dropped.
    body = unary_union([geoms["inner"].buffer(0), (geoms["wall"] or Polygon()).buffer(0)])
    stair = None
    for p in sorted(_polys(geoms.get("stair")), key=lambda q: -q.area):
        p = p.buffer(0)
        if not (STAIR_MIN_M2 <= p.area <= STAIR_MAX_M2):
            continue
        if p.exterior.intersection(body.buffer(0.4)).length >= STAIR_CONTACT * p.exterior.length:
            others = unary_union([q for _, q in rooms])
            p = p.difference(others.buffer(0.05)).buffer(0)
            parts = _polys(p)
            if parts and max(parts, key=lambda q: q.area).area >= STAIR_MIN_M2:
                stair = max(parts, key=lambda q: q.area)
                rooms.append(("stair", stair))
            break
    # circulation = interior not covered by any room (halls, corridors, entry)
    covered = unary_union([p for _, p in rooms]).buffer(0.05)
    rest = geoms["inner"].difference(covered)
    rest = rest.buffer(-0.3).buffer(0.3)
    for p in _polys(rest):
        if p.area >= 1.0:
            rooms.append(("circulation", p))
    footprint = unary_union([geoms["inner"], *(p for _, p in rooms), geoms["wall"] or Polygon()]).buffer(0.01).buffer(-0.01)
    if not isinstance(footprint, Polygon):
        parts = _polys(footprint)
        footprint = max(parts, key=lambda p: p.area) if parts else None
    if footprint is None or footprint.is_empty:
        return {"reject": "empty_footprint"}
    # drop room pieces that lie outside the kept footprint (detached parts)
    rooms = [(t, p) for t, p in rooms if t == "balcony" or p.intersection(footprint).area >= 0.5 * p.area]
    if not any(t in ("living", "bedroom") for t, _ in rooms):
        return {"reject": "no_habitable_room"}
    if stair is not None and any(t == "stair" for t, _ in rooms):
        # the stairwell's outer sides become exterior wall of the footprint
        t_w = max(float(plan.get("wall_depth", 4.0)) * m_per_unit, 0.15)
        edge = footprint.exterior.intersection(stair.buffer(0.05))
        if not edge.is_empty:
            geoms["wall"] = unary_union([geoms["wall"] or Polygon(), edge.buffer(t_w / 2, cap_style=2).intersection(footprint.buffer(t_w / 2))])
    minx, miny, maxx, maxy = footprint.bounds
    if max(maxx - minx, maxy - miny) > 24.0:
        return {"reject": "too_large"}
    # centre the plan at the origin
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    tr = lambda g: affinity.translate(g, -cx, -cy) if g is not None else None
    out["footprint"] = tr(footprint)
    out["rooms"] = [(t, tr(p)) for t, p in rooms]
    for k in ("wall", "door", "window", "front_door"):
        out[k] = tr(geoms[k]) if geoms[k] is not None else Polygon()
    out["wall_depth_m"] = float(plan.get("wall_depth", 4.0)) * m_per_unit
    return out


def entrance_side(footprint: Polygon, front_door) -> str:
    c = front_door.centroid
    minx, miny, maxx, maxy = footprint.bounds
    d = {"W": c.x - minx, "E": maxx - c.x, "N": c.y - miny, "S": maxy - c.y}
    return min(d, key=d.get)


def bbox(g) -> Polygon:
    return box(*g.bounds)
