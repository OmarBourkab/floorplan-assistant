"""Procedural reference generator B0 (report Table 19), CPU only.

A double-loaded corridor runs inward from the entrance; rooms are sliced
off the two zones on either side in proportion to their target areas. The
result is rendered in the fixed palette, so it goes through exactly the same
vectorizer and rule engine as a diffusion sample. It answers "what does a
non-learned method achieve" and lets the whole system run before the
diffusion model is trained.
"""
from __future__ import annotations

import random

import numpy as np
from shapely.geometry import LineString, Polygon, box

from fpa.generator.conditioning import Conditioning
from fpa.palette import IDX
from fpa.preprocessing.rasterize import Canvas

CORRIDOR = 1.2
MAX_ZONE = 4.6  # deepest room zone of a home with storeys (span < 5 m on every floor)
OPEN_GAP = 1.2  # opening of an open room towards the corridor (multi-storey)
T_EXT, T_INT = 0.25, 0.15


def _frame(side: str, X: float, Y: float, ox: float = 0.0, oy: float = 0.0):
    """local (u inward from entrance, v across) <-> global (x east, y south).
    Returns (to_global, to_local, length along u, width along v)."""
    if side == "S":
        return (lambda u, v: (ox - X / 2 + v, oy + Y / 2 - u)), (lambda x, y: (oy + Y / 2 - y, x - ox + X / 2)), Y, X
    if side == "N":
        return (lambda u, v: (ox + X / 2 - v, oy - Y / 2 + u)), (lambda x, y: (y - oy + Y / 2, ox + X / 2 - x)), Y, X
    if side == "E":
        return (lambda u, v: (ox + X / 2 - u, oy - Y / 2 + v)), (lambda x, y: (ox + X / 2 - x, y - oy + Y / 2)), X, Y
    return (lambda u, v: (ox - X / 2 + u, oy + Y / 2 - v)), (lambda x, y: (x - ox + X / 2, oy + Y / 2 - y)), X, Y


def _snap_cuts(cuts: list[float], targets: list[float], lo: float, hi: float, min_len: float = 1.6, reach: float = 1.0) -> list[float]:
    """Move room boundaries onto wall lines of the floor below (wall hints)
    when one is within reach, keeping every room at least min_len long."""
    out = list(cuts)
    for i, c in enumerate(out):
        near = sorted(targets, key=lambda t: abs(t - c))
        for t in near:
            if abs(t - c) > reach:
                break
            prev = out[i - 1] if i > 0 else lo
            nxt = out[i + 1] if i + 1 < len(out) else hi
            if t - prev >= min_len and nxt - t >= min_len:
                out[i] = t
                break
    return out


class ProceduralGenerator:
    name = "procedural"
    places_stair = True  # multi-storey: the ground-floor stair core is placed here, not by conditioning

    def sample(self, cond: Conditioning, canvas: Canvas, n: int, seeds: list[int]) -> list[np.ndarray]:
        return [self._one(cond, canvas, s) for s in seeds[:n]]

    def _one(self, cond: Conditioning, canvas: Canvas, seed: int) -> np.ndarray:
        rng = random.Random(seed)
        spec = cond.spec
        bx = Polygon(cond.boundary).bounds
        X, Y = bx[2] - bx[0], bx[3] - bx[1]
        to_g, to_l, Lc, Wc = _frame(spec.entrance, X, Y, (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2)
        stair_req = next((r for r in spec.rooms if r.type == "stair"), None)
        rooms = [r for r in spec.rooms if r.type not in ("circulation", "balcony", "stair")]
        balconies = [r for r in spec.rooms if r.type == "balcony"]
        open_plan = any({spec.room(a).type, spec.room(b).type} == {"kitchen", "living"} for a, b in spec.adjacency)
        stair_cell = None  # (zone, u0, u1)
        if cond.stair:  # upper floor: zones rebuilt around the stair core of the floor below
            loc = [to_l(x, y) for x, y in cond.stair]
            su0, su1 = min(u for u, _ in loc), max(u for u, _ in loc)
            sv0, sv1 = min(v for _, v in loc), max(v for _, v in loc)
            if sv0 < 0.6:
                zs, corr = (0.0, sv1), (sv1, min(Wc, sv1 + CORRIDOR))
                other = (corr[1], Wc)
            else:
                zs, corr = (sv0, Wc), (max(0.0, sv0 - CORRIDOR), sv0)
                other = (0.0, corr[0])
            zones = {"A": zs}
            if other[1] - other[0] >= 2.0:
                zones["B"] = other
            stair_cell = ("A", su0, su1)
        else:
            double = Wc >= 6.0
            if double:
                vA = (Wc - CORRIDOR) / 2 + rng.uniform(-0.15, 0.15) * (Wc - CORRIDOR)
                zones = {"A": (0.0, vA), "B": (vA + CORRIDOR, Wc)}
                corr = (vA, vA + CORRIDOR)
            else:
                zones = {"A": (CORRIDOR, Wc)}
                corr = (0.0, CORRIDOR)
            if stair_req is not None:  # ground floor: stair core next to the entrance hall
                depth = zones["A"][1] - zones["A"][0]
                sl = min(max(stair_req.target_area / max(depth, 0.5), 1.2), max(1.2, 0.35 * Lc))
                stair_cell = ("A", 0.0, sl)
        double = "B" in zones
        # assign rooms to zones: living (+kitchen) first in A, then balance
        order = [r for r in rooms if r.type == "living"] + [r for r in rooms if r.type == "kitchen"]
        rest = [r for r in rooms if r not in order]
        rng.shuffle(rest)
        rest.sort(key=lambda r: {"bedroom": 0, "bathroom": 1, "storage": 2}.get(r.type, 3))
        za: dict[str, list] = {z: [] for z in zones}
        free = {z: (0.0, Lc) for z in zones}
        if stair_cell is not None:
            z, u0, u1 = stair_cell
            free[z] = (u1, Lc) if u0 < 0.6 else (0.0, u0)
        load = {z: 0.0 for z in zones}
        for r in order:
            za["A"].append(r)
            load["A"] += r.target_area
        # keep required pairs (e.g. bedroom + en-suite bathroom) side by side
        partner = {}
        for a_id, b_id in spec.adjacency:
            ta, tb = spec.room(a_id).type, spec.room(b_id).type
            if {ta, tb} == {"bedroom", "bathroom"}:
                bed, bath = (a_id, b_id) if ta == "bedroom" else (b_id, a_id)
                partner[bed] = bath
        groups, used = [], set()
        for r in rest:
            if r.id in used:
                continue
            g = [r]
            if r.id in partner:
                g.append(spec.room(partner[r.id]))
                used.add(partner[r.id])
            used.add(r.id)
            groups.append(g)
        cap = {z: max(free[z][1] - free[z][0], 0.1) * max(zones[z][1] - zones[z][0], 0.1) for z in zones}
        for g in groups:
            z = min(zones, key=lambda q: load[q] / cap[q])
            za[z].extend(g)
            load[z] += sum(r.target_area for r in g)
        if stair_req is not None and not cond.stair and double:
            # ground floor of a home with storeys has few rooms: place the
            # corridor by load so one small room does not fill a whole side
            la = load["A"] + stair_req.target_area
            span_v = Wc - CORRIDOR
            # both sides <= MAX_ZONE deep: upstairs the cross walls may not be
            # carried, so the corridor wall and the facade must hold the span
            lo, hi = max(2.4, span_v - MAX_ZONE), min(span_v - 2.4, MAX_ZONE)
            vA = float(np.clip(span_v * la / max(la + load["B"], 1e-9), lo, max(lo, hi)))
            zones = {"A": (0.0, vA), "B": (vA + CORRIDOR, Wc)}
            corr = (vA, vA + CORRIDOR)
            sl = min(max(stair_req.target_area / vA, 1.2), max(1.2, 0.35 * Lc))
            stair_cell = ("A", 0.0, sl)
            free["A"] = (sl, Lc)
        # wall hints of the floor below: cross walls (u = const) per zone
        hint_u: dict[str, list[float]] = {z: [] for z in zones}
        for x0, y0, x1, y1 in cond.hints:
            (ua, va), (ub, vb) = to_l(x0, y0), to_l(x1, y1)
            if abs(ua - ub) > 0.05:
                continue
            for z, (v0, v1) in zones.items():
                ov = min(max(va, vb), v1) - max(min(va, vb), v0)
                if ov >= 0.5 * (v1 - v0):
                    hint_u[z].append((ua + ub) / 2)
        # slices
        cells = []  # (room, zone, u0, u1, v0, v1)
        for z, lst in za.items():
            if not lst:
                continue
            v0, v1 = zones[z]
            a0, a1 = free[z]
            w = np.array([max(r.target_area * rng.uniform(0.9, 1.1), 1.5 * (v1 - v0)) for r in lst])
            if stair_req is not None and w.sum() / (v1 - v0) < 0.8 * (a1 - a0):
                # homes with storeys: rooms keep their size, the spare length
                # of the zone stays hall (circulation)
                w = w / (v1 - v0)
            else:
                w = w / w.sum() * (a1 - a0)
            end = a0 + float(w.sum()) if w.sum() < (a1 - a0) - 1e-6 else a1
            cuts = list(a0 + np.cumsum(w)[:-1])
            if hint_u[z]:
                cuts = _snap_cuts(cuts + ([end] if end < a1 else []), hint_u[z], a0, a1)
                if end < a1:
                    end = cuts.pop()
            bounds_u = [a0, *cuts, end]
            for r, u0, u1 in zip(lst, bounds_u[:-1], bounds_u[1:]):
                cells.append((r, z, u0, u1, v0, v1))
        if stair_cell is not None and stair_req is not None:
            z, u0, u1 = stair_cell
            cells.append((stair_req, z, u0, u1, *zones[z]))
        # ---- render -------------------------------------------------------
        lab = np.zeros((canvas.size, canvas.size), np.uint8)
        G = lambda u0, u1, v0, v1: Polygon([to_g(u0, v0), to_g(u1, v0), to_g(u1, v1), to_g(u0, v1)])
        foot = G(0, Lc, 0, Wc)
        canvas.fill(lab, foot, IDX["circulation"])
        for r, z, u0, u1, v0, v1 in cells:
            canvas.fill(lab, G(u0, u1, v0, v1), IDX[r.type])
        living = next((c for c in cells if c[0].type == "living"), None)
        # balconies outside the living room (or the largest room)
        host = living or (max((c for c in cells if c[0].type != "stair"), key=lambda c: (c[3] - c[2]) * (c[5] - c[4]), default=None))
        bal_doors = []
        for i, b in enumerate(balconies):
            if host is None:
                break
            _, z, u0, u1, v0, v1 = host
            depth = max(1.2, min(2.0, b.target_area / max(u1 - u0, 1.0)))
            outer = v0 == 0.0
            bv0, bv1 = (-depth, 0.0) if outer else (Wc, Wc + depth)
            seg = (u1 - u0) / max(len(balconies), 1)
            gap = 0.3 if len(balconies) > 1 else 0.0  # keep balconies separate rooms
            canvas.fill(lab, G(u0 + i * seg + gap / 2, u0 + (i + 1) * seg - gap / 2, bv0, bv1), IDX["balcony"])
            bal_doors.append(((u0 + (i + 0.5) * seg), 0.0 if outer else Wc))
        walls: list[tuple[LineString, float]] = []
        L = lambda a, b: LineString([to_g(*a), to_g(*b)])
        for (a, b) in (((0, 0), (Lc, 0)), ((Lc, 0), (Lc, Wc)), ((Lc, Wc), (0, Wc)), ((0, Wc), (0, 0))):
            walls.append((L(a, b), T_EXT))
        doors, windows = [], []
        for r, z, u0, u1, v0, v1 in cells:
            # side of the cell that faces the corridor / the exterior
            if abs(v1 - corr[0]) < 1e-6:
                corr_v, ext_v = v1, v0
            else:
                corr_v, ext_v = v0, v1
            is_open = r.type in ("living", "stair") or (r.type == "kitchen" and open_plan)
            if not is_open:
                walls.append((L((u0, corr_v), (u1, corr_v)), T_INT))
                dw = min(0.9, (u1 - u0) - 0.4)
                doors.append(((u0 + u1) / 2, corr_v, dw))
            elif stair_req is not None and u1 - u0 > 1.0:
                # homes with storeys: open rooms keep a corridor wall with a
                # wide opening (<= door_gap_m), so the wall line carries load
                # and lines up with the wall of the next floor
                g = min(OPEN_GAP, (u1 - u0) - 0.5)
                um = (u0 + u1) / 2
                walls.append((L((u0, corr_v), (um - g / 2, corr_v)), T_INT))
                walls.append((L((um + g / 2, corr_v), (u1, corr_v)), T_INT))
            if u1 < Lc - 1e-6:
                nxt = next((c for c in cells if c[1] == z and abs(c[2] - u1) < 1e-6), None)
                both_open = nxt is not None and {r.type, nxt[0].type} == {"kitchen", "living"} and open_plan
                if not both_open:
                    walls.append((L((u1, v0), (u1, v1)), T_INT))
            if r.type in ("living", "bedroom", "kitchen", "bathroom"):
                ww = min(1.6 if r.type != "bathroom" else 0.6, (u1 - u0) - 0.6)
                if ww > 0.4 and ext_v in (0.0, Wc):
                    windows.append(((u0 + u1) / 2, ext_v, ww))
        for ln, t in walls:
            canvas.fill(lab, ln.buffer(t / 2, cap_style=3), IDX["wall"])
        for u, v, w in windows:
            canvas.fill(lab, L((u - w / 2, v), (u + w / 2, v)).buffer(T_EXT / 2 + 0.01, cap_style=2), IDX["window"])
        for u, v, w in doors:
            canvas.fill(lab, L((u - w / 2, v), (u + w / 2, v)).buffer(T_INT / 2 + 0.02, cap_style=2), IDX["door"])
        for u, v in bal_doors:
            canvas.fill(lab, L((u - 0.45, v), (u + 0.45, v)).buffer(T_EXT / 2 + 0.02, cap_style=2), IDX["door"])
        if cond.entrance_mark:  # upper floors have no front door: access is the stair
            cu = (corr[0] + corr[1]) / 2
            canvas.fill(lab, L((0.0, cu - 0.5), (0.0, cu + 0.5)).buffer(T_EXT / 2 + 0.02, cap_style=2), IDX["front_door"])
        return lab
