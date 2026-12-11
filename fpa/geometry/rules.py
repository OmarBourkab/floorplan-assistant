"""Deterministic rule engine R(P; theta_rules) (WBS 5.2, Section 3.2.4 block 4).

Four checkers: span, room size (area + width), load path, egress; for homes
with storeys a fifth, vertical (stair core, footprint and bearing walls line
up with the floor below; see check_vertical). The checks
are necessary, not sufficient, conditions for structural soundness: the
system is a human-in-the-loop assistant, not a structural certification.
Thresholds come from the config (Table 13) and are never tuned on data.
"""
from __future__ import annotations

from collections import defaultdict, deque

from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize, polylabel, unary_union

from fpa.schema import ValidationReport, VectorPlan, Violation


def _room_at(plan: VectorPlan, pt) -> tuple[str | None, str | None]:
    P = Point(pt)
    for r in plan.rooms:
        if Polygon(r.polygon).buffer(1e-6).contains(P):
            return r.id, r.type
    return None, None


def span_of(region: Polygon) -> float:
    """Eq. (6) generalised (issue log I-08): diameter of the largest circle
    inscribed in the region. Equals min{a, b} for a rectangle a x b, and
    gives the arm width (not the bounding-box side) for L-shaped regions."""
    c = polylabel(region, tolerance=0.02)
    return 2.0 * region.exterior.distance(c)


def check_span(plan: VectorPlan, rules: dict) -> list[Violation]:
    """Eq. (6): violation if the span sigma(R) of a region enclosed by bearing
    walls exceeds sigma_max."""
    # bearing lines with openings <= door_gap bridged (a lintel spans them),
    # the same runs the bearing designation uses (issue log I-21)
    lines = [LineString([w.a, w.b]) for w in plan.walls if w.exterior] + bearing_runs(plan, gap=rules.get("door_gap_m", 1.3))
    if not lines:
        return []
    regions = list(polygonize(unary_union(lines)))
    out = []
    fp = Polygon(plan.footprint)
    for reg in regions:
        if reg.area < 1.0 or not fp.buffer(0.01).contains(reg.representative_point()):
            continue
        sigma = span_of(reg)
        if sigma > rules["max_span_m"] + 1e-6:
            rp = reg.representative_point()
            rid, rt = _room_at(plan, (rp.x, rp.y))
            out.append(Violation(rule="span", room=rid, room_type=rt, measured=round(sigma, 2),
                                 limit=rules["max_span_m"], location=(round(rp.x, 2), round(rp.y, 2)),
                                 message=f"clear span {sigma:.2f} m between bearing walls exceeds {rules['max_span_m']} m"))
    return out


def room_width(poly: Polygon, half_wall: float = 0.11) -> float:
    """Smallest horizontal dimension ~ diameter of the largest inscribed circle
    of the clear room area."""
    clear = poly.buffer(-half_wall, join_style=2)
    if clear.is_empty:
        return 0.0
    if clear.geom_type == "MultiPolygon":
        clear = max(clear.geoms, key=lambda g: g.area)
    c = polylabel(clear, tolerance=0.02)
    return 2.0 * clear.exterior.distance(c)


def check_room_size(plan: VectorPlan, rules: dict) -> list[Violation]:
    mins = {"living": rules["min_area_habitable_m2"], "bedroom": rules["min_area_habitable_m2"],
            "kitchen": rules["min_area_kitchen_m2"], "bathroom": rules["min_area_bathroom_m2"],
            "stair": rules.get("min_area_stair_m2", 3.0)}
    out = []
    for r in plan.rooms:
        poly = Polygon(r.polygon)
        loc = poly.representative_point()
        loc = (round(loc.x, 2), round(loc.y, 2))
        if r.type in mins and r.area < mins[r.type] - 1e-6:
            out.append(Violation(rule="room_area", room=r.id, room_type=r.type, measured=round(r.area, 2),
                                 limit=mins[r.type], location=loc,
                                 message=f"{r.id} has {r.area:.1f} m², minimum is {mins[r.type]} m²"))
        if r.type in ("living", "bedroom"):
            w = room_width(poly)
            if w < rules["min_width_habitable_m"] - 1e-6:
                out.append(Violation(rule="room_width", room=r.id, room_type=r.type, measured=round(w, 2),
                                     limit=rules["min_width_habitable_m"], location=loc,
                                     message=f"{r.id} is {w:.2f} m wide, minimum is {rules['min_width_habitable_m']} m"))
    return out


def bearing_runs(plan: VectorPlan, gap: float = 1.3, only_bearing: bool = True) -> list[LineString]:
    """Interior (bearing) walls merged along their line, door gaps bridged."""
    lines: dict[tuple[str, float], list[tuple[float, float]]] = defaultdict(list)
    coord: dict[tuple[str, float], float] = {}  # exact coordinate of each line (the key is rounded)
    for w in plan.walls:
        if (w.bearing or not only_bearing) and not w.exterior:
            (x0, y0), (x1, y1) = w.a, w.b
            if abs(x0 - x1) < 1e-6:
                k = ("v", round(x0, 2))
                lines[k].append((min(y0, y1), max(y0, y1)))
                coord.setdefault(k, x0)
            else:
                k = ("h", round(y0, 2))
                lines[k].append((min(x0, x1), max(x0, x1)))
                coord.setdefault(k, y0)
    runs = []
    for (ax, _), iv in lines.items():
        c = coord[(ax, _)]
        iv.sort()
        s, e = iv[0]
        for s0, s1 in iv[1:] + [(1e9, 1e9)]:
            if s0 - e <= gap:
                e = max(e, s1)
            else:
                runs.append(LineString([(c, s), (c, e)]) if ax == "v" else LineString([(s, c), (e, c)]))
                s, e = s0, s1
    return runs


def check_load_path(plan: VectorPlan, rules: dict) -> list[Violation]:
    out = []
    fp = Polygon(plan.footprint)
    ext_len = sum(LineString([w.a, w.b]).length for w in plan.walls if w.exterior)
    if not fp.is_valid or abs(ext_len - fp.exterior.length) > 0.02 * fp.exterior.length + 0.1:
        c = fp.representative_point()
        out.append(Violation(rule="load_path", measured=round(ext_len, 2), limit=round(fp.exterior.length, 2),
                             location=(round(c.x, 2), round(c.y, 2)),
                             message="exterior walls do not form a closed ring"))
    # every interior wall run longer than min_bearing_m must rest on the
    # exterior ring or another wall at both ends (no free-standing walls,
    # no gaps at junctions)
    runs = bearing_runs(plan, only_bearing=False)
    # snapping tolerance + half a wall thickness: a wall end inside the body of
    # the wall it meets is a closed junction, not a gap
    tol = rules["snap_tol_m"] + 0.11
    min_len = rules.get("min_bearing_m", 2.0)
    for i, r in enumerate(runs):
        if r.length < min_len:
            continue
        others = unary_union([fp.exterior] + [s for j, s in enumerate(runs) if j != i])
        for end in (Point(r.coords[0]), Point(r.coords[-1])):
            d = end.distance(others)
            if d > tol:
                rid, rt = _room_at(plan, (end.x, end.y))
                out.append(Violation(rule="load_path", room=rid, room_type=rt, measured=round(d, 2),
                                     limit=tol, location=(round(end.x, 2), round(end.y, 2)),
                                     message="wall ends without support (free-standing wall or junction gap)"))
    return out


def connectivity_graph(plan: VectorPlan) -> dict[str, set[str]]:
    g: dict[str, set[str]] = {r.id: set() for r in plan.rooms}
    for o in plan.openings:
        if o.type in ("door", "open") and len(o.rooms) == 2:
            a, b = o.rooms
            g.setdefault(a, set()).add(b)
            g.setdefault(b, set()).add(a)
    return g


def check_egress(plan: VectorPlan, rules: dict) -> list[Violation]:
    """Every room reachable from the entrance (upper floors: from the stair,
    whose id is stored as entrance_room by fpa/building.py)."""
    if plan.entrance_room is None:
        c = Polygon(plan.footprint).representative_point()
        return [Violation(rule="egress", location=(round(c.x, 2), round(c.y, 2)), message="no entrance found")]
    g = connectivity_graph(plan)
    seen, q = {plan.entrance_room}, deque([plan.entrance_room])
    while q:
        for n in g.get(q.popleft(), ()):
            if n not in seen:
                seen.add(n)
                q.append(n)
    out = []
    for r in plan.rooms:
        if r.id not in seen:
            c = Polygon(r.polygon).representative_point()
            src = "the stair" if any(q.id == plan.entrance_room and q.type == "stair" for q in plan.rooms) else "the entrance"
            out.append(Violation(rule="egress", room=r.id, room_type=r.type, location=(round(c.x, 2), round(c.y, 2)),
                                 message=f"{r.id} cannot be reached from {src}"))
    return out


# ------------------------------------------------------------ multi-storey ---
def stair_of(plan: VectorPlan):
    st = [r for r in plan.rooms if r.type == "stair"]
    return max(st, key=lambda r: Polygon(r.polygon).area) if st else None


def supported_share(seg: LineString, supports, tol: float) -> float:
    """Share of the length of `seg` that lies within tol of the supports."""
    if seg.length < 1e-6:
        return 1.0
    return seg.intersection(supports.buffer(tol, cap_style=2)).length / seg.length


def lower_supports(lower: VectorPlan, gap: float = 1.3):
    """Lines that can carry a wall above: exterior ring + bearing wall runs of
    the floor below; openings <= gap are bridged (a lintel carries the wall)."""
    return unary_union([Polygon(lower.footprint).exterior] + bearing_runs(lower, gap=gap))


def check_vertical(plan: VectorPlan, rules: dict, lower: VectorPlan | None = None) -> list[Violation]:
    """Vertical load path of a storey (necessary conditions, Section 3.2.4):
    1. the storey has a stair core;
    2. upper floors: the stair core lies over the one below (IoU >= stair_iou_min),
    3. the footprint does not overhang the floor below,
    4. every bearing wall stands on a bearing wall or the exterior ring of the
       floor below (>= vertical_support_share of its length). Walls that are
       not carried are first turned into light partitions by
       fpa.building.stack_designate; a wall that is still bearing here is one
       the floor needs (e.g. for the span) and has nothing under it."""
    out: list[Violation] = []
    st = stair_of(plan)
    fp = Polygon(plan.footprint)
    c = fp.representative_point()
    if st is None:
        return [Violation(rule="vertical", location=(round(c.x, 2), round(c.y, 2)),
                          message="no stair core found on this storey")]
    if lower is None:
        return out
    lst = stair_of(lower)
    if lst is not None:
        a, b = Polygon(st.polygon), Polygon(lst.polygon)
        iou = a.intersection(b).area / max(a.union(b).area, 1e-9)
        if iou < rules.get("stair_iou_min", 0.7):
            p = a.representative_point()
            out.append(Violation(rule="vertical", room=st.id, room_type="stair", measured=round(iou, 2),
                                 limit=rules.get("stair_iou_min", 0.7), location=(round(p.x, 2), round(p.y, 2)),
                                 message=f"stair core is not above the stair below (overlap IoU {iou:.2f})"))
    over = fp.difference(Polygon(lower.footprint).buffer(rules["snap_tol_m"] + 0.15, join_style=2))
    if over.area > 0.5:
        p = over.representative_point()
        out.append(Violation(rule="vertical", measured=round(over.area, 2), limit=0.5, location=(round(p.x, 2), round(p.y, 2)),
                             message=f"footprint overhangs the floor below by {over.area:.1f} m²"))
    sup = lower_supports(lower)
    tol = rules["snap_tol_m"] + 0.11
    need = rules.get("vertical_support_share", 0.9)
    for w in plan.walls:
        if w.exterior or not w.bearing:
            continue
        seg = LineString([w.a, w.b])
        sh = supported_share(seg, sup, tol)
        if sh < need:
            m = seg.interpolate(0.5, normalized=True)
            rid, rt = _room_at(plan, (m.x, m.y))
            out.append(Violation(rule="vertical", room=rid, room_type=rt, measured=round(sh, 2), limit=need,
                                 location=(round(m.x, 2), round(m.y, 2)),
                                 message=f"bearing wall has no wall below it ({sh * 100:.0f}% supported)"))
    return out


CHECKERS = (check_span, check_room_size, check_load_path, check_egress)


def validate(plan: VectorPlan, rules: dict, multi: bool = False, lower: VectorPlan | None = None,
             level: int | None = None) -> ValidationReport:
    """All checks of one storey. multi=True adds the vertical check (homes
    with storeys); `lower` is the validated floor below (None on the ground floor)."""
    vs: list[Violation] = []
    for chk in CHECKERS:
        vs.extend(chk(plan, rules))
    if multi:
        vs.extend(check_vertical(plan, rules, lower))
    if level is not None:
        vs = [v.model_copy(update={"floor": level}) for v in vs]
    return ValidationReport(valid=not vs, violations=vs,
                            metrics={"total_area_m2": round(plan.total_area(), 2), "n_rooms": len(plan.rooms)})


def vectorization_failure(msg: str, floor: int | None = None) -> ValidationReport:
    """Step 4 of Section 5.2: a failed vectorization counts as a load-path
    violation (severity 3) and is never forwarded."""
    return ValidationReport(valid=False, violations=[Violation(rule="vectorization", message=msg, floor=floor)])
