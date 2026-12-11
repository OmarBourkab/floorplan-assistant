"""Layout prior and conditioning renderer c(s) (Sections 3.1.3-3.1.4, FR-GEN-01..03).

The conditioning image is what ControlNet sees:
- the footprint (grey),
- one disc per room in the colour of its type, radius proportional to sqrt(area),
- the stair core, drawn exactly (stair colour) when the home has storeys:
  on the ground floor it is placed by `place_stair`, on an upper floor it is
  copied from the floor below so the cores line up,
- wall hints (thin dark lines): the bearing walls of the floor below, so the
  upper floor puts its own walls on top of them,
- the entrance mark on the requested side (north = top); upper floors have no
  entrance mark, their access is the stair.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import networkx as nx
import numpy as np
from shapely.geometry import Point, Polygon, box

from fpa.palette import COLORS, IDX
from fpa.preprocessing.rasterize import Canvas
from fpa.schema import Spec

SIDE_VEC = {"N": (0.0, -1.0), "S": (0.0, 1.0), "E": (1.0, 0.0), "W": (-1.0, 0.0)}
HINT_RGB = (40, 40, 40)
HINT_WIDTH_M = 0.1


@dataclass
class Conditioning:
    spec: Spec
    boundary: list[tuple[float, float]]
    seeds: dict[str, tuple[float, float]] = field(default_factory=dict)
    repulsion: float = 1.0
    rect_footprint: bool = False
    depth_factor: float = 1.0  # kept for compatibility; the span directive reshapes the boundary
    split: list[str] = field(default_factory=list)  # room ids whose seed is split in two
    history: list[str] = field(default_factory=list)
    raw_brief: str | None = None  # used by baseline B1 (no parser)
    # multi-storey (fpa/building.py)
    level: int = 0  # storey index; > 0: boundary and stair are fixed by the floor below
    stair: list[tuple[float, float]] | None = None  # stair core polygon (metres)
    hints: list[tuple[float, float, float, float]] = field(default_factory=list)  # walls below
    entrance_mark: bool = True

    @property
    def locked(self) -> bool:
        """Upper floors keep the footprint of the floor below."""
        return self.level > 0

    def prompt(self) -> str:
        c = self.spec.counts()
        parts = [f"{n} {t}{'s' if n > 1 else ''}" for t, n in sorted(c.items()) if t != "circulation"]
        head = "residential floor plan, upper floor" if not self.entrance_mark else "residential floor plan"
        tail = ""
        if self.entrance_mark:
            tail = ", entrance " + {"N": "north", "S": "south", "E": "east", "W": "west"}[self.spec.entrance]
        return f"{head}, {', '.join(parts)}, {int(self.spec.total_area)} m2{tail}"


def layout_prior(spec: Spec, boundary: list[tuple[float, float]], seed: int = 0, repulsion: float = 1.0,
                 stair: list[tuple[float, float]] | None = None) -> dict[str, tuple[float, float]]:
    """Force-directed placement of one seed per room inside the boundary;
    rooms that must be adjacent are pulled together, the entrance hub is
    pinned to the entrance side. A given stair core keeps its seed at its own
    centre and pushes the other seeds out of it."""
    poly = Polygon(boundary)
    minx, miny, maxx, maxy = poly.bounds
    G = nx.Graph()
    for r in spec.rooms:
        G.add_node(r.id, w=r.target_area)
    for a, b in spec.adjacency:
        G.add_edge(a, b, weight=2.0)
    hub = next((r.id for r in spec.rooms if r.type == "circulation"), next((r.id for r in spec.rooms if r.type == "living"), spec.rooms[0].id))
    living = next((r.id for r in spec.rooms if r.type == "living"), hub)
    for r in spec.rooms:
        if r.id != hub and r.type in ("bedroom", "bathroom", "storage", "kitchen", "living", "stair"):
            G.add_edge(hub, r.id, weight=1.0 if r.type == "stair" else 0.5)
        elif r.type == "balcony" and r.id != living:  # balconies hang off the living room
            G.add_edge(living, r.id, weight=1.0)
    sx, sy = SIDE_VEC[spec.entrance]
    G.add_node("_entrance")
    G.add_edge("_entrance", hub, weight=3.0)
    fixed_pos = {"_entrance": (sx, sy)}
    k = 1.2 * repulsion / math.sqrt(max(len(G), 1))
    pos = nx.spring_layout(G, pos={**{n: np.random.default_rng(seed + i).uniform(-0.5, 0.5, 2) for i, n in enumerate(G)}, **fixed_pos},
                           fixed=["_entrance"], k=k, seed=seed, iterations=200)
    out = {}
    cx, cy, hw, hh = (minx + maxx) / 2, (miny + maxy) / 2, (maxx - minx) / 2, (maxy - miny) / 2
    # stretch the layout over the whole footprint: spring layouts come out
    # bunched together, while the training seeds (room centroids) cover the plan
    xy = np.array([pos[r.id] for r in spec.rooms], float)
    lo, hi = xy.min(0), xy.max(0)
    span = np.where(hi - lo > 1e-9, hi - lo, 1.0)
    norm = (xy - lo) / span * 2 - 1
    core = Polygon(stair) if stair else None
    for r, (x, y) in zip(spec.rooms, norm):
        if core is not None and r.type == "stair":
            c = core.representative_point()
            out[r.id] = (round(c.x, 3), round(c.y, 3))
            continue
        p = Point(cx + 0.75 * hw * float(x), cy + 0.75 * hh * float(y))
        if core is not None and core.buffer(0.6).contains(p):
            # push the seed out of the stair core, away from its centre
            c = core.centroid
            d = np.array([p.x - c.x, p.y - c.y])
            d = d / (np.linalg.norm(d) or 1.0)
            ext = core.buffer(0.6).exterior
            p = ext.interpolate(ext.project(Point(c.x + d[0] * 50, c.y + d[1] * 50)))
            p = Point(p.x + d[0] * 0.5, p.y + d[1] * 0.5)
        if not poly.contains(p):
            p = poly.exterior.interpolate(poly.exterior.project(p)).buffer(0.5).intersection(poly).centroid
        out[r.id] = (round(p.x, 3), round(p.y, 3))
    return out


def place_stair(boundary: list[tuple[float, float]], entrance: str, seed: int = 0,
                width: float = 2.3, length: float = 2.7) -> list[tuple[float, float]]:
    """Stair core of the ground floor of a multi-storey home, against a side
    wall next to the entrance so the entry hall leads to it; the upper floors
    copy it. Default 2.3 x 2.7 m: a dogleg (two flights of ~1.05 m and a
    landing) for 2.9 m floor-to-floor, close to the stair cores in the
    training data (median 6.8 m2)."""
    rng = random.Random(seed)
    minx, miny, maxx, maxy = Polygon(boundary).bounds
    inset = 0.15  # inside the exterior wall
    side = rng.choice((-1, 1))  # which side wall
    off = 1.4  # entry hall depth between the entrance wall and the stair
    if entrance in "NS":
        length = min(length, (maxy - miny) - off - 2 * inset)
        x0 = minx + inset if side < 0 else maxx - inset - width
        y0 = maxy - inset - off - length if entrance == "S" else miny + inset + off
        r = box(x0, y0, x0 + width, y0 + length)
    else:
        length = min(length, (maxx - minx) - off - 2 * inset)
        y0 = miny + inset if side < 0 else maxy - inset - width
        x0 = maxx - inset - off - length if entrance == "E" else minx + inset + off
        r = box(x0, y0, x0 + length, y0 + width)
    return [(round(x, 3), round(y, 3)) for x, y in list(r.exterior.coords)[:-1]]


def render_condition(cond: Conditioning, canvas: Canvas) -> np.ndarray:
    """3 x H x W conditioning image as uint8 RGB (H, W, 3)."""
    import cv2

    img = np.zeros((canvas.size, canvas.size, 3), np.uint8)
    lab = np.zeros((canvas.size, canvas.size), np.uint8)
    canvas.fill(lab, Polygon(cond.boundary), 1)
    img[lab == 1] = (128, 128, 128)
    for r in cond.spec.rooms:
        if r.id not in cond.seeds or (r.type == "stair" and cond.stair):
            continue
        cx, cy = canvas.to_px(np.array(cond.seeds[r.id]))
        rad = max(2, int(round(math.sqrt(r.target_area / math.pi) * 0.7 * canvas.ppm)))
        col = tuple(int(c) for c in COLORS[IDX[r.type]])
        cv2.circle(img, (int(round(cx)), int(round(cy))), rad, col, -1)
    # wall hints (bearing walls of the floor below)
    th = max(1, int(round(HINT_WIDTH_M * canvas.ppm)))
    for x0, y0, x1, y1 in cond.hints:
        a = np.round(canvas.to_px(np.array([x0, y0]))).astype(int)
        b = np.round(canvas.to_px(np.array([x1, y1]))).astype(int)
        cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), HINT_RGB, th)
    # stair core, exact
    if cond.stair:
        m = np.zeros((canvas.size, canvas.size), np.uint8)
        canvas.fill(m, Polygon(cond.stair), 1)
        img[m == 1] = COLORS[IDX["stair"]]
    # entrance mark
    if cond.entrance_mark:
        poly = Polygon(cond.boundary)
        minx, miny, maxx, maxy = poly.bounds
        sx, sy = SIDE_VEC[cond.spec.entrance]
        ex = (minx + maxx) / 2 + sx * (maxx - minx) / 2
        ey = (miny + maxy) / 2 + sy * (maxy - miny) / 2
        px, py = canvas.to_px(np.array([ex, ey]))
        col = tuple(int(c) for c in COLORS[IDX["front_door"]])
        cv2.rectangle(img, (int(px) - 8, int(py) - 8), (int(px) + 8, int(py) + 8), col, -1)
    return img
