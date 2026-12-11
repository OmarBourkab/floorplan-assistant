"""Deterministic 3D module (WBS 5.3, Section 5.5 "3D generation", FR-3D-01..07).

The extrusion is the authoritative geometry: walls (with door and window
openings cut as gaps + lintels/sills), floor slab and coloured room floors.
Axes of the mesh: x = east, y = up, z = south (right-handed, Y-up, as used by
OBJ/glTF viewers). The optional generative voxel detailing (detail_net.py)
can only add voxels outside the frozen ones (Section 3.2.3).
"""
from __future__ import annotations

import numpy as np
import trimesh
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from fpa.palette import COLORS, IDX
from fpa.schema import VectorPlan

DOOR_H, WIN_SILL, WIN_H = 2.1, 0.9, 2.1
SLAB = 0.2  # floor slab thickness; floor-to-floor height = storey_height_m + SLAB
RISER_MAX, TREAD = 0.18, 0.26


class NotValidatedError(RuntimeError):
    """Raised when a plan that did not pass the rule engine reaches the 3D module (S2.7)."""


def _box(x0, x1, y0, y1, z0, z1, color) -> trimesh.Trimesh:
    """Axis-aligned box from plan coords (x, y_plan) and heights z0..z1."""
    ext = [abs(x1 - x0), abs(z1 - z0), abs(y1 - y0)]
    m = trimesh.creation.box(extents=ext)
    m.apply_translation([(x0 + x1) / 2, (z0 + z1) / 2, (y0 + y1) / 2])
    m.visual.face_colors = np.tile(np.array([*color, 255], np.uint8), (len(m.faces), 1))
    return m


def _prism(poly: Polygon, z0: float, z1: float, color) -> trimesh.Trimesh:
    m = trimesh.creation.extrude_polygon(poly, z1 - z0)  # extrudes along +Z
    # plan (x, y) + height h -> mesh (x, h, y)
    v = m.vertices.copy()
    m.vertices = np.column_stack([v[:, 0], v[:, 2] + z0, v[:, 1]])
    m.invert() if np.linalg.det(np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]])) < 0 else None
    m.visual.face_colors = np.tile(np.array([*color, 255], np.uint8), (len(m.faces), 1))
    return m


def extrude(plan: VectorPlan, rules: dict, validated: bool = True, roof: bool = False) -> trimesh.Trimesh:
    """Single storey (the authoritative extrusion of one validated plan)."""
    if not validated:
        raise NotValidatedError("only validated plans are forwarded to the 3D module (S2.7)")
    return trimesh.util.concatenate(_storey(plan, rules, z=0.0, roof=roof))


def _storey(plan: VectorPlan, rules: dict, z: float = 0.0, roof: bool = False, slab_void: Polygon | None = None,
            stair_up: bool = False, stair_void: bool = False) -> list[trimesh.Trimesh]:
    """Meshes of one storey whose floor is at height z. slab_void: opening in
    this floor's slab (stair from the floor below); stair_up: draw the flights
    to the next floor inside the stair core; stair_void: top floor, railing
    around the stair opening."""
    H = rules["storey_height_m"]
    wall_c, slab_c = (235, 235, 230), (150, 150, 150)
    parts: list[trimesh.Trimesh] = []
    fp = Polygon(plan.footprint)
    slab = fp.difference(slab_void) if slab_void is not None else fp
    for g in getattr(slab, "geoms", [slab]):
        if g.area > 0.01:
            parts.append(_prism(g, z - SLAB, z, slab_c))
    for r in plan.rooms:
        poly = Polygon(r.polygon)
        if r.type == "balcony":
            parts.append(_prism(poly, z - 0.15, z, slab_c))
        if r.type == "stair":
            if stair_up:
                parts.extend(stair_flights(poly, z, H + SLAB, toward=_hall_point(plan, r.id)))
            if stair_void:
                parts.extend(_void_railing(poly, plan, z))
            continue
        col = tuple(int(c) for c in COLORS[IDX[r.type]])
        parts.append(_prism(poly.buffer(-0.05, join_style=2), z, z + 0.02, col))
        if r.type == "balcony":  # railing
            ring = poly.exterior.difference(fp.buffer(0.05))
            for g in getattr(ring, "geoms", [ring]):
                if g.length > 0.1:
                    parts.append(_prism(g.buffer(0.03, cap_style=2), z, z + 1.0, (90, 90, 90)))
    for w in plan.walls:
        seg = LineString([w.a, w.b])
        L = seg.length
        if L < 0.05:
            continue
        horiz = abs(w.a[1] - w.b[1]) < 1e-6
        t = w.thickness
        ops = []
        for o in plan.openings:
            if o.type == "open" or (o.axis == "h") != horiz:
                continue
            if seg.distance(Point(o.center)) < max(t, 0.15):
                s = seg.project(Point(o.center))
                ops.append((max(0.0, s - o.width / 2), min(L, s + o.width / 2), o.type))
        ops.sort()
        (x0, y0), (x1, y1) = w.a, w.b
        d = np.array([x1 - x0, y1 - y0]) / L

        def piece(s0, s1, z0, z1):
            if s1 - s0 < 1e-3 or z1 - z0 < 1e-3:
                return
            p0, p1 = np.array([x0, y0]) + d * s0, np.array([x0, y0]) + d * s1
            if horiz:
                parts.append(_box(p0[0], p1[0], p0[1] - t / 2, p0[1] + t / 2, z + z0, z + z1, wall_c))
            else:
                parts.append(_box(p0[0] - t / 2, p0[0] + t / 2, p0[1], p1[1], z + z0, z + z1, wall_c))

        cur = 0.0
        for s0, s1, kind in ops:
            if s0 > cur:
                piece(cur, s0, 0.0, H)
            if kind in ("door", "front_door"):
                piece(s0, s1, DOOR_H, H)
            else:  # window: sill + lintel
                piece(s0, s1, 0.0, WIN_SILL)
                piece(s0, s1, WIN_H, H)
            cur = max(cur, s1)
        if cur < L:
            piece(cur, L, 0.0, H)
    if roof:
        parts.append(_prism(fp, z + H, z + H + SLAB, slab_c))
    return parts


def _hall_point(plan: VectorPlan, stair_id: str):
    """Where the stair is entered from: an opening to the hall or living
    room (else the footprint centre)."""
    types = {r.id: r.type for r in plan.rooms}
    for o in plan.openings:
        if stair_id in o.rooms and len(o.rooms) == 2:
            other = next(q for q in o.rooms if q != stair_id)
            if types.get(other) in ("circulation", "living"):
                return o.center
    c = Polygon(plan.footprint).centroid
    return (c.x, c.y)


def stair_boxes(core: Polygon, rise_total: float, toward=None) -> tuple[str, list[tuple[float, float, float, float, float]]]:
    """Solid steps inside a rectangular stair core, rising rise_total: a
    straight flight when the core is long enough, otherwise a dogleg (two
    flights side by side and a half landing). The flight starts at the end of
    the core nearest to `toward` (the hall). Returns the stair kind
    ("straight" | "dogleg") and boxes (x0, x1, y0, y1, top) in plan metres,
    heights relative to the floor. Used by the mesh and by the IFC writers."""
    x0, y0, x1, y1 = core.buffer(-0.05, join_style=2).bounds
    along_x = (x1 - x0) >= (y1 - y0)
    L, W = (x1 - x0, y1 - y0) if along_x else (y1 - y0, x1 - x0)
    n = int(np.ceil(rise_total / RISER_MAX))
    rise = rise_total / n
    mid = (x0 + x1) / 2 if along_x else (y0 + y1) / 2
    start_low = True if toward is None else (toward[0] if along_x else toward[1]) <= mid
    a_lo, a_hi = (x0, x1) if along_x else (y0, y1)
    b_lo = y0 if along_x else x0
    boxes = []

    def step(s0, s1, t0, t1, top):
        a0, a1 = (a_lo + s0, a_lo + s1) if start_low else (a_hi - s1, a_hi - s0)
        b0, b1 = b_lo + t0, b_lo + t1
        boxes.append((a0, a1, b0, b1, top) if along_x else (b0, b1, a0, a1, top))

    if L >= (n - 1) * TREAD:
        tread = L / n
        for i in range(n):
            step(i * tread, (i + 1) * tread, 0.0, W, (i + 1) * rise)
        return "straight", boxes
    n1 = n // 2
    n2 = n - n1
    land = min(W / 2, max(0.9, L - n1 * TREAD))
    tread1 = (L - land) / n1
    tread2 = (L - land) / max(n2 - 1, 1)
    for i in range(n1):  # first flight on one half, away from the hall
        step(i * tread1, (i + 1) * tread1, 0.0, W / 2 - 0.02, (i + 1) * rise)
    step(L - land, L, 0.0, W, n1 * rise)  # half landing
    for i in range(n2 - 1):  # second flight on the other half, coming back
        e = L - land - i * tread2
        step(e - tread2, e, W / 2 + 0.02, W, (n1 + i + 1) * rise)
    return "dogleg", boxes


def stair_flights(core: Polygon, z: float, rise_total: float, toward=None, color=(205, 200, 190)) -> list[trimesh.Trimesh]:
    _, boxes = stair_boxes(core, rise_total, toward)
    return [_box(a0, a1, b0, b1, z, z + top, color) for a0, a1, b0, b1, top in boxes]


def _void_railing(core: Polygon, plan: VectorPlan, z: float) -> list[trimesh.Trimesh]:
    """Railing around the stair opening of the top floor, on the sides that
    have no wall."""
    walls = [LineString([w.a, w.b]).buffer(w.thickness / 2 + 0.05, cap_style=2) for w in plan.walls]
    ring = core.exterior
    free = ring.difference(unary_union(walls)) if walls else ring
    out = []
    for g in getattr(free, "geoms", [free]):
        if g.length > 0.3:
            out.append(_prism(g.buffer(0.03, cap_style=2), z, z + 1.0, (90, 90, 90)))
    return out


def extrude_building(plans: list[VectorPlan], rules: dict, validated: bool = True, roof: bool = False) -> trimesh.Scene:
    """Stacked storeys (floor k at k * (storey height + slab)). One scene node
    per storey ("floor_0", "floor_1", ...) so the viewer can show or hide
    floors. Stair flights run from each floor to the next, the slab above
    has an opening over them, the top floor has a railing around it."""
    if not validated:
        raise NotValidatedError("only validated plans are forwarded to the 3D module (S2.7)")
    H = rules["storey_height_m"]
    S = len(plans)
    scene = trimesh.Scene()
    for k, p in enumerate(plans):
        z = k * (H + SLAB)
        below = plans[k - 1] if k > 0 else None
        void = None
        if below is not None:
            st = [r for r in below.rooms if r.type == "stair"]
            if st:
                void = Polygon(max(st, key=lambda r: Polygon(r.polygon).area).polygon).buffer(-0.05, join_style=2)
        parts = _storey(p, rules, z=z, roof=roof and k == S - 1, slab_void=void,
                        stair_up=S > 1 and k < S - 1, stair_void=S > 1 and k == S - 1)
        scene.add_geometry(trimesh.util.concatenate(parts), node_name=f"floor_{k}", geom_name=f"floor_{k}")
    return scene


def voxelize(mesh: trimesh.Trimesh, pitch: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Voxel grid of the extrusion; every occupied voxel is frozen (the
    generative detailing may only fill the free ones)."""
    vg = mesh.voxelized(pitch).fill()
    occ = vg.matrix.astype(bool)
    return occ, occ.copy()
