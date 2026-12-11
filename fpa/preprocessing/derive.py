"""Derived annotations: specification, adjacency graph and template briefs
(report Section 4.5, FR-DATA-08)."""
from __future__ import annotations

import random

from shapely.geometry import Polygon

from fpa.preprocessing.resplan import entrance_side
from fpa.schema import RoomReq, Spec

NUM = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}
SIDE = {"N": "north", "E": "east", "S": "south", "W": "west"}


def room_ids(rooms: list[tuple[str, Polygon]]) -> list[str]:
    seen: dict[str, int] = {}
    ids = []
    for t, _ in rooms:
        seen[t] = seen.get(t, 0) + 1
        ids.append(f"{t}_{seen[t]}")
    return ids


def adjacency(rooms: list[tuple[str, Polygon]], ids: list[str], wall_m: float) -> list[tuple[str, str]]:
    """Edge when two rooms share a wall (or an opening): their boundaries are
    closer than ~1.5 wall thicknesses along at least 0.8 m."""
    gap = max(wall_m, 0.1) * 0.75 + 0.05
    grown = [p.buffer(gap, join_style=2) for _, p in rooms]
    edges = []
    for i in range(len(rooms)):
        for j in range(i + 1, len(rooms)):
            if not grown[i].intersects(grown[j]):
                continue
            inter = grown[i].intersection(grown[j])
            if inter.area / (2 * gap) >= 0.8:
                edges.append((ids[i], ids[j]))
    return edges


def derive_spec(plan: dict) -> Spec:
    rooms = sorted(plan["rooms"], key=lambda r: (r[0], -r[1].area))
    ids = room_ids(rooms)
    reqs = [RoomReq(id=i, type=t, target_area=round(p.area, 2)) for i, (t, p) in zip(ids, rooms)]
    total = round(sum(r.target_area for r in reqs), 2)
    fp = plan["footprint"]
    return Spec(
        rooms=reqs,
        adjacency=adjacency(rooms, ids, plan.get("wall_depth_m", 0.2)),
        total_area=total,
        entrance=entrance_side(fp, plan["front_door"]),
        boundary=[tuple(map(lambda v: round(v, 3), c)) for c in list(fp.exterior.coords)[:-1]],
    )


def _count_phrase(n: int, word: str, rng: random.Random) -> str:
    w = NUM.get(n, str(n)) if rng.random() < 0.6 else str(n)
    return f"{w} {word}{'s' if n != 1 else ''}"


def make_briefs(spec: Spec, n: int = 3, seed: int = 0) -> list[str]:
    """Template briefs with lexical variation. Free-form briefs used for the
    parser robustness test are written by hand (tests/data/free_form_briefs)."""
    rng = random.Random(seed)
    c = spec.counts()
    types = {r.id: r.type for r in spec.rooms}
    open_plan = any({types[a], types[b]} == {"kitchen", "living"} for a, b in spec.adjacency)
    out = []
    for k in range(n):
        parts = []
        if c.get("bedroom"):
            parts.append(_count_phrase(c["bedroom"], rng.choice(["bedroom", "bedroom"]), rng))
        if c.get("bathroom"):
            parts.append(_count_phrase(c["bathroom"], rng.choice(["bathroom", "bathroom"]), rng))
        if c.get("kitchen"):
            if open_plan:
                parts.append(rng.choice(["an open-plan kitchen and living area", "an open kitchen with living room"]))
            else:
                parts.append(rng.choice(["a separate kitchen", "a closed kitchen"]))
                parts.append("a living room")
        elif c.get("living"):
            parts.append("a living room")
        if c.get("living", 0) > 1:
            parts.append(_count_phrase(c["living"] - 1 if open_plan else c["living"] - 1, "extra living space", rng))
        if c.get("balcony"):
            parts.append(_count_phrase(c["balcony"], "balcony", rng).replace("balconys", "balconies"))
        if c.get("storage"):
            parts.append(_count_phrase(c["storage"], "storage room", rng))
        area = int(round(spec.total_area))
        if c.get("stair"):  # one level with a stair core (the plan itself is a single level)
            parts.append(rng.choice(["a staircase", "a stair core", "a stairwell"]))
            head = rng.choice([f"A {area} m² level with", f"{area} m2 floor with",
                               f"Design a {area} square metre level with"])
        else:
            head = rng.choice([
                f"A single-storey {area} m² home with",
                f"Design a {area} square metre apartment with",
                f"I need a one-level residence of about {area} m², with",
                f"{area} m2 flat:",
            ])
        body = ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1]
        tail = rng.choice([f", and a {SIDE[spec.entrance]}-facing entrance.",
                           f". The entrance should be on the {SIDE[spec.entrance]} side.",
                           f"; entry from the {SIDE[spec.entrance]}."])
        out.append(f"{head} {body}{tail}")
    return out
