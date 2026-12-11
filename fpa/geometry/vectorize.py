"""Raster-to-vector conversion Phi(x) (WBS 5.1, Section 3.2.4 blocks 1-3).

1. palette quantization -> room instances (connected components per class)
2. wall pixels are assigned to the nearest room, giving a gap-free partition
   of the footprint (this is what guarantees closed wall junctions)
3. Douglas-Peucker simplification + orthogonal snapping; x/y coordinates of
   all rooms are clustered together within the snapping tolerance, so that
   neighbouring rooms share exactly the same wall lines
4. shared boundaries become interior walls (or open connections when the
   raster has no wall pixels there), the footprint ring becomes exterior walls
5. doors / windows / front door are detected from their palette classes
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.ops import linemerge, unary_union

from fpa.palette import IDX, NAMES, ROOM_IDX, WALLISH_IDX
from fpa.preprocessing.rasterize import Canvas
from fpa.schema import VectorPlan, VOpening, VRoom, VWall


class VectorizationError(RuntimeError):
    pass


@dataclass
class VecParams:
    min_room_m2: float = 0.8
    dp_eps_px: float = 1.5
    snap_tol_m: float = 0.15
    open_min_m: float = 0.6
    half_wall_m: float = 0.11
    bearing_share: float = 0.5
    bearing_mode: str = "supported"  # "supported" (default) | "extent_share" (report Table 13 original)
    min_bearing_m: float = 2.0
    door_gap_m: float = 1.3
    t_ext: float = 0.25
    t_bear: float = 0.20
    t_part: float = 0.10

    @classmethod
    def from_cfg(cls, cfg: dict) -> "VecParams":
        r = cfg["rules"]
        t = r["wall_thickness_m"]
        return cls(snap_tol_m=r["snap_tol_m"], bearing_share=r["bearing_share"],
                   bearing_mode=r.get("bearing_mode", "supported"), min_bearing_m=r.get("min_bearing_m", 2.0),
                   t_ext=t["exterior"], t_bear=t["bearing"], t_part=t["partition"],
                   min_room_m2=r.get("min_room_fragment_m2", 0.8))


# ----------------------------------------------------------------------------
def _cluster(values: np.ndarray, tol: float) -> dict[float, float]:
    """1-D clustering: values closer than tol (chained) map to their mean."""
    v = np.sort(np.unique(values))
    if v.size == 0:
        return {}
    groups, cur = [], [v[0]]
    for x in v[1:]:
        if x - cur[-1] <= tol:
            cur.append(x)
        else:
            groups.append(cur)
            cur = [x]
    groups.append(cur)
    out = {}
    for g in groups:
        m = float(np.mean(g))
        for x in g:
            out[float(x)] = m
    return out


def _orthogonalize(pts: np.ndarray) -> np.ndarray:
    """Replace diagonal edges by an L-shaped corner (orthogonal scope, Section 1.2.3)."""
    out = []
    n = len(pts)
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        out.append(a)
        if abs(a[0] - b[0]) > 1e-6 and abs(a[1] - b[1]) > 1e-6:
            # choose the corner that keeps the longer leg first
            out.append(np.array([b[0], a[1]]) if abs(b[0] - a[0]) >= abs(b[1] - a[1]) else np.array([a[0], b[1]]))
    return np.array(out)


def _clean_ring(pts: np.ndarray) -> np.ndarray:
    """Drop duplicate and collinear vertices of an axis-aligned ring."""
    keep = [p for i, p in enumerate(pts) if i == 0 or np.abs(p - pts[i - 1]).max() > 1e-9]
    pts = np.array(keep)
    if len(pts) > 1 and np.abs(pts[0] - pts[-1]).max() < 1e-9:
        pts = pts[:-1]
    changed = True
    while changed and len(pts) > 3:
        changed = False
        n = len(pts)
        for i in range(n):
            a, b, c = pts[i - 1], pts[i], pts[(i + 1) % n]
            if (abs(a[0] - b[0]) < 1e-9 and abs(b[0] - c[0]) < 1e-9) or (abs(a[1] - b[1]) < 1e-9 and abs(b[1] - c[1]) < 1e-9):
                pts = np.delete(pts, i, axis=0)
                changed = True
                break
    return pts


def _axis_segments(geom) -> list[LineString]:
    """Explode lines into straight 2-point segments."""
    segs = []
    lines = [geom] if isinstance(geom, LineString) else list(getattr(geom, "geoms", []))
    for ln in lines:
        if not isinstance(ln, LineString):
            continue
        c = list(ln.coords)
        for a, b in zip(c[:-1], c[1:]):
            if np.hypot(b[0] - a[0], b[1] - a[1]) > 1e-6:
                segs.append(LineString([a, b]))
    return segs


def _merge_collinear(segs: list[LineString]) -> list[LineString]:
    if not segs:
        return []
    merged = linemerge(MultiLineString(segs)) if len(segs) > 1 else segs[0]
    out = []
    for ln in ([merged] if isinstance(merged, LineString) else list(merged.geoms)):
        c = np.asarray(ln.coords)
        # split at corners
        start = 0
        for i in range(1, len(c) - 1):
            d1, d2 = c[i] - c[i - 1], c[i + 1] - c[i]
            if abs(d1[0] * d2[1] - d1[1] * d2[0]) > 1e-9:
                out.append(LineString([c[start], c[i]]))
                start = i
        out.append(LineString([c[start], c[-1]]))
    return out


def bearing_flags(int_segs: list[LineString], footprint: Polygon, p: VecParams) -> list[bool]:
    """Bearing designation of interior wall segments (Table 13). Exterior
    walls are always bearing. Interior, mode "supported" (default, issue
    I-07): wall runs (door gaps <= door_gap_m bridged) of >= min_bearing_m
    whose two ends rest on the exterior ring or on another such run; free-
    standing runs are pruned iteratively. Mode "extent_share" (report
    original): the run spans >= bearing_share of the footprint extent."""
    ext_ring = footprint.exterior
    minx, miny, maxx, maxy = footprint.bounds
    lines: dict[tuple[str, float], list[tuple[float, float]]] = {}
    for s in int_segs:
        (x0, y0), (x1, y1) = s.coords
        if abs(x0 - x1) < 1e-6:
            lines.setdefault(("v", round(x0, 2)), []).append((min(y0, y1), max(y0, y1)))
        else:
            lines.setdefault(("h", round(y0, 2)), []).append((min(x0, x1), max(x0, x1)))
    runs: list[tuple[tuple[str, float], float, float]] = []
    for key, iv in lines.items():
        iv.sort()
        cs, ce = iv[0]
        for s0, s1 in iv[1:] + [(1e9, 1e9)]:
            if s0 - ce <= p.door_gap_m:
                ce = max(ce, s1)
            else:
                runs.append((key, cs, ce))
                cs, ce = s0, s1
    if p.bearing_mode == "extent_share":
        bearing_lines = set()
        for key, cs, ce in runs:
            extent = (maxy - miny) if key[0] == "v" else (maxx - minx)
            if ce - cs >= p.bearing_share * extent:
                bearing_lines.add(key)
        out = []
        for s in int_segs:
            (x0, y0), (x1, y1) = s.coords
            key = ("v", round(x0, 2)) if abs(x0 - x1) < 1e-6 else ("h", round(y0, 2))
            out.append(key in bearing_lines)
        return out

    def seg(r):
        (ax, c), a0, a1 = r
        return LineString([(c, a0), (c, a1)]) if ax == "v" else LineString([(a0, c), (a1, c)])

    cand = [i for i, r in enumerate(runs) if r[2] - r[1] >= p.min_bearing_m]
    geo = {i: seg(runs[i]) for i in cand}
    tol = p.snap_tol_m + p.half_wall_m + 1e-6
    changed = True
    while changed:
        changed = False
        for i in list(cand):
            others = unary_union([ext_ring] + [geo[j] for j in cand if j != i])
            ln = geo[i]
            if not all(Point(q).distance(others) <= tol for q in (ln.coords[0], ln.coords[-1])):
                cand.remove(i)
                changed = True
    spans = [runs[i] for i in cand]
    out = []
    for s in int_segs:
        (x0, y0), (x1, y1) = s.coords
        key = ("v", round(x0, 2)) if abs(x0 - x1) < 1e-6 else ("h", round(y0, 2))
        lo, hi = (min(y0, y1), max(y0, y1)) if key[0] == "v" else (min(x0, x1), max(x0, x1))
        out.append(any(k == key and a0 - 1e-6 <= lo and hi <= a1 + 1e-6 for k, a0, a1 in spans))
    return out


def redesignate(plan: VectorPlan, p: VecParams) -> VectorPlan:
    """Re-run the bearing designation on a (possibly edited) vector plan."""
    fp = Polygon(plan.footprint)
    ints = [w for w in plan.walls if not w.exterior]
    flags = bearing_flags([LineString([w.a, w.b]) for w in ints], fp, p)
    walls = [w for w in plan.walls if w.exterior]
    for w, br in zip(ints, flags):
        walls.append(w.model_copy(update={"bearing": br, "thickness": p.t_bear if br else p.t_part}))
    return plan.model_copy(update={"walls": walls})


# ----------------------------------------------------------------------------
def vectorize(label: np.ndarray, canvas: Canvas, params: VecParams | None = None) -> VectorPlan:
    p = params or VecParams()
    ppm = canvas.ppm
    lab = label
    foot = lab != IDX["background"]
    foot = ndimage.binary_fill_holes(cv2.morphologyEx(foot.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))).astype(bool)
    if foot.sum() < 10 * ppm * ppm:
        raise VectorizationError("footprint smaller than 10 m2")
    # keep the largest footprint component
    n, cc = cv2.connectedComponents(foot.astype(np.uint8), connectivity=4)
    if n > 2:
        sizes = np.bincount(cc.ravel())
        sizes[0] = 0
        foot = cc == sizes.argmax()

    # 1. room instances
    inst = np.zeros(lab.shape, np.int32)
    types: list[str] = []
    min_px = p.min_room_m2 * ppm * ppm
    for ci in ROOM_IDX:
        m = ((lab == ci) & foot).astype(np.uint8)
        if not m.any():
            continue
        k, comp, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
        for j in range(1, k):
            if stats[j, cv2.CC_STAT_AREA] >= min_px:
                types.append(NAMES[ci])
                inst[comp == j] = len(types)
    if not types:
        raise VectorizationError("no room found")
    # 2. partition of the footprint: every footprint pixel -> nearest room
    _, (iy, ix) = ndimage.distance_transform_edt(inst == 0, return_indices=True)
    part = inst[iy, ix]
    part[~foot] = 0

    # 3. contours -> simplified, orthogonal rings (pixel coords)
    rings: dict[int, np.ndarray] = {}
    for k in range(1, len(types) + 1):
        m = (part == k).astype(np.uint8)
        if m.sum() < min_px * 0.5:
            continue
        # upsample x2 so that contours follow pixel edges of both neighbours
        cs, _ = cv2.findContours(cv2.resize(m, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST),
                                 cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        c = cv2.approxPolyDP(c, p.dp_eps_px * 2, True)[:, 0, :].astype(np.float64) / 2.0
        if len(c) < 3:
            continue
        rings[k] = _orthogonalize(c)
    if not rings:
        raise VectorizationError("no room polygon")
    tol = p.snap_tol_m * ppm
    allpts = np.concatenate(list(rings.values()))
    mx, my = _cluster(allpts[:, 0], tol), _cluster(allpts[:, 1], tol)
    polys: dict[int, Polygon] = {}
    for k, r in rings.items():
        q = np.array([[mx[float(x)], my[float(y)]] for x, y in r])
        q = _clean_ring(q)
        if len(q) < 3:
            continue
        poly = Polygon(canvas.to_m(q)).buffer(0)
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda g: g.area)
        if poly.area >= p.min_room_m2 * 0.5:
            polys[k] = poly
    if not polys:
        raise VectorizationError("all rooms degenerate after snapping")
    # structural footprint: everything except balconies (railings are not walls)
    is_bal = {k: types[k - 1] == "balcony" for k in polys}
    struct_parts = [g for k, g in polys.items() if not is_bal[k]] or list(polys.values())
    footprint = unary_union(struct_parts).buffer(1e-6, join_style=2).buffer(-1e-6, join_style=2)
    if footprint.geom_type != "Polygon":
        footprint = max(footprint.geoms, key=lambda g: g.area)
    footprint = Polygon(footprint.exterior)
    # drop balconies that do not touch the building
    polys = {k: g for k, g in polys.items() if not is_bal[k] or g.distance(footprint) < 0.3}

    # room ids: type_k by decreasing area
    order = sorted(polys, key=lambda k: (types[k - 1], -polys[k].area))
    rid, cnt = {}, {}
    for k in order:
        t = types[k - 1]
        cnt[t] = cnt.get(t, 0) + 1
        rid[k] = f"{t}_{cnt[t]}"

    # 4. walls from boundaries
    def wallish_at(pt_m: np.ndarray, normal: np.ndarray) -> bool:
        for s in np.linspace(-p.half_wall_m * 1.6, p.half_wall_m * 1.6, 7):
            x, y = canvas.to_px(pt_m + normal * s)
            xi, yi = int(round(x)), int(round(y))
            if 0 <= yi < lab.shape[0] and 0 <= xi < lab.shape[1] and lab[yi, xi] in WALLISH_IDX:
                return True
        return False

    walls_raw: list[tuple[LineString, bool]] = []
    opens: list[VOpening] = []
    ext_ring = footprint.exterior
    keys = list(polys)
    for k in keys:
        if is_bal[k]:
            continue
        b = polys[k].boundary.intersection(ext_ring)
        for s in _axis_segments(b):
            walls_raw.append((s, True))
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if not polys[a].buffer(1e-3).intersects(polys[b]):
                continue
            shared = polys[a].boundary.intersection(polys[b].boundary)
            for s in _merge_collinear(_axis_segments(shared)):
                L = s.length
                if L < 0.05:
                    continue
                (x0, y0), (x1, y1) = s.coords
                d = np.array([x1 - x0, y1 - y0]) / L
                nrm = np.array([-d[1], d[0]])
                ts = np.arange(0.05, L, 0.1)
                flags = [wallish_at(np.array([x0, y0]) + d * t, nrm) for t in ts]
                # split into wall runs / open runs
                run_start, cur = 0, flags[0] if flags else True
                for j in range(1, len(flags) + 1):
                    if j == len(flags) or flags[j] != cur:
                        t0, t1 = (0.0 if run_start == 0 else ts[run_start] - 0.05), (L if j == len(flags) else ts[j] - 0.05)
                        pa, pb = np.array([x0, y0]) + d * t0, np.array([x0, y0]) + d * t1
                        if cur or (t1 - t0) < p.open_min_m:
                            if not (is_bal[a] or is_bal[b]):
                                walls_raw.append((LineString([pa, pb]), False))
                        else:
                            c = (pa + pb) / 2
                            opens.append(VOpening(type="open", center=(float(c[0]), float(c[1])), width=float(t1 - t0),
                                                  axis="h" if abs(d[0]) > abs(d[1]) else "v", rooms=[rid[a], rid[b]]))
                        if j < len(flags):
                            run_start, cur = j, flags[j]
    # merge collinear interior pieces belonging to the same line
    ext_segs = _merge_collinear([s for s, e in walls_raw if e])
    int_segs = _merge_collinear([s for s, e in walls_raw if not e])

    flags = bearing_flags(int_segs, footprint, p)
    walls: list[VWall] = []
    for s in ext_segs:
        (x0, y0), (x1, y1) = s.coords
        walls.append(VWall(a=(x0, y0), b=(x1, y1), exterior=True, bearing=True, thickness=p.t_ext))
    for s, br in zip(int_segs, flags):
        (x0, y0), (x1, y1) = s.coords
        walls.append(VWall(a=(x0, y0), b=(x1, y1), exterior=False, bearing=br, thickness=p.t_bear if br else p.t_part))

    # 5. openings from palette classes
    def cell_at(pt_m) -> int:
        x, y = canvas.to_px(pt_m)
        xi, yi = int(round(x)), int(round(y))
        if 0 <= yi < part.shape[0] and 0 <= xi < part.shape[1]:
            return int(part[yi, xi])
        return 0

    entrance_room = None
    for cls in ("door", "window", "front_door"):
        m = (lab == IDX[cls]).astype(np.uint8)
        if not m.any():
            continue
        k, comp, stats, cent = cv2.connectedComponentsWithStats(m, connectivity=8)
        for j in range(1, k):
            w, h = stats[j, cv2.CC_STAT_WIDTH], stats[j, cv2.CC_STAT_HEIGHT]
            if stats[j, cv2.CC_STAT_AREA] < 4:
                continue
            c = canvas.to_m(cent[j])
            axis = "h" if w >= h else "v"
            width = max(w, h) / ppm
            nrm = np.array([0.0, 1.0]) if axis == "h" else np.array([1.0, 0.0])
            sides = {cell_at(c + nrm * 0.45), cell_at(c - nrm * 0.45)}
            rooms = sorted(rid[s] for s in sides if s in rid)
            # snap onto nearest wall of matching axis
            best, bd = None, 1e9
            for wl in walls:
                if (axis == "h") != (abs(wl.a[1] - wl.b[1]) < 1e-6):
                    continue
                dd = LineString([wl.a, wl.b]).distance(LineString([c - 0.01, c + 0.01]))
                if dd < bd:
                    best, bd = wl, dd
            if best is not None and bd < 0.6:
                if axis == "h":
                    c = np.array([c[0], best.a[1]])
                else:
                    c = np.array([best.a[0], c[1]])
            opens.append(VOpening(type=cls, center=(float(c[0]), float(c[1])), width=float(width), axis=axis, rooms=rooms))
            if cls == "front_door" and rooms:
                entrance_room = rooms[0]

    vrooms = []
    for k in order:
        shrunk = polys[k].buffer(-p.half_wall_m, join_style=2)
        vrooms.append(VRoom(id=rid[k], type=types[k - 1],
                            polygon=[(round(x, 3), round(y, 3)) for x, y in list(polys[k].exterior.coords)[:-1]],
                            area=round(float(max(shrunk.area, 0.0)), 3)))
    return VectorPlan(footprint=[(round(x, 3), round(y, 3)) for x, y in list(footprint.exterior.coords)[:-1]],
                      rooms=vrooms, walls=walls, openings=opens, entrance_room=entrance_room)


def rasterize_vector(plan: VectorPlan, canvas: Canvas) -> np.ndarray:
    """Room-class label map of a vector plan (used for the IoU metric)."""
    lab = np.zeros((canvas.size, canvas.size), np.uint8)
    for r in plan.rooms:
        canvas.fill(lab, Polygon(r.polygon), IDX[r.type])
    return lab
