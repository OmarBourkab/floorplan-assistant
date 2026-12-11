"""Prompt parser pi(b, Omega) (WBS 4.1): brief -> schema-valid Spec.

Backends: "rules" (default), "slm" (small language model, fine-tuned or off
the shelf, fpa/parser/slm.py), "openai" (any OpenAI-compatible endpoint such
as Ollama or LM Studio), "hf" (local 4-bit LLM, report Section 3.1.2). All of
them go through the same schema validation, retry loop and default filling
(FR-PARSE-03/05).
"""
from __future__ import annotations

import math
import random

from pydantic import ValidationError

from fpa.parser.rules_parser import parse_brief_dict
from fpa.schema import RoomReq, Spec

# typical area shares used when the brief gives no per-room areas
TYPICAL = {"living": 22.0, "bedroom": 12.0, "kitchen": 9.0, "bathroom": 4.5, "balcony": 4.5,
           "storage": 3.0, "circulation": 8.0}


class ParseError(RuntimeError):
    pass


STAIR_M2 = 6.2  # dogleg stair core 2.3 x 2.7 m (configs/default.yaml: building)


def split_program(counts: dict[str, int], storeys: int) -> dict[str, list[int]]:
    """Floor of every room of a multi-storey home: day rooms (living, kitchen,
    storage) on the ground floor, bedrooms upstairs, one bathroom per bedroom
    floor first, then the ground floor; floors are kept close in area, since
    they share one footprint. Returns type -> list of floor indices."""
    load = [0.0] * storeys
    out: dict[str, list[int]] = {t: [] for t in counts}

    def put(t, k):
        out.setdefault(t, []).append(k)
        load[k] += TYPICAL[t]

    for t in ("living", "kitchen", "storage"):
        for i in range(counts.get(t, 0)):
            put(t, 0 if (t != "living" or i == 0) else min(range(1, storeys), key=lambda q: load[q]))
    upper = list(range(1, storeys))
    for _ in range(counts.get("bedroom", 0)):
        k_up = min(upper, key=lambda q: load[q])
        put("bedroom", 0 if load[0] + TYPICAL["bedroom"] <= load[k_up] - 4.0 else k_up)
    nb = counts.get("bathroom", 0)
    bed_floors = sorted({k for k in out.get("bedroom", [])}, key=lambda q: -out["bedroom"].count(q))
    order = [k for k in bed_floors if k > 0] + [0] + [k for k in bed_floors if k == 0]
    for i in range(nb):
        if i < len(order):
            put("bathroom", order[i])
        else:  # extra bathrooms go to the floor with the most bedrooms per bathroom
            put("bathroom", max(range(storeys), key=lambda q: out.get("bedroom", []).count(q) - out["bathroom"].count(q)))
    for i in range(counts.get("balcony", 0)):  # balconies upstairs, top floor first
        put("balcony", upper[-1 - (i % len(upper))])
    # a floor with nothing habitable gets a family room
    for k in upper:
        if not any(k in out.get(t, []) for t in ("bedroom", "living")):
            put("living", k)
    return out


def spec_from_dict(d: dict, boundary=None) -> Spec:
    """Fill defaults (FR-PARSE-05) and build the Spec."""
    counts = {k: int(v) for k, v in (d.get("counts") or {}).items() if int(v) > 0 and k in TYPICAL}
    counts.setdefault("living", 1)
    if "bathroom" not in counts:
        counts["bathroom"] = 1
    if "kitchen" not in counts:
        counts["kitchen"] = 1
    storeys = int(d.get("storeys") or 1)
    storeys = max(1, min(3, storeys))
    n_rooms = sum(counts.values())
    if storeys == 1:
        counts.setdefault("circulation", 1 if n_rooms >= 4 else 0)
    counts.pop("stair", None)
    counts = {k: v for k, v in counts.items() if v > 0}
    if boundary is None:
        boundary = d.get("boundary")
    if storeys == 1:
        floors = {t: [0] * n for t, n in counts.items()}
    else:
        counts.pop("circulation", None)  # one landing / hall per floor, added below
        floors = split_program(counts, storeys)
        floors["circulation"] = list(range(storeys))
        floors["stair"] = list(range(storeys))
    area = d.get("area")
    if boundary is not None and not area:
        from shapely.geometry import Polygon

        area = Polygon(boundary).area * 0.88 * storeys  # net of walls
    if not area:
        area = sum(TYPICAL.get(t, STAIR_M2) * len(ks) for t, ks in floors.items())
    area = float(area)
    rooms = []
    for t in ("living", "kitchen", "bedroom", "bathroom", "balcony", "storage", "circulation", "stair"):
        for i, k in enumerate(floors.get(t, [])):
            base = STAIR_M2 if t == "stair" else TYPICAL[t] * (1.15 if (t == "bedroom" and i == 0) else 1.0)
            rooms.append(RoomReq(id=f"{t}_{i + 1}", type=t, target_area=base, floor=k))
    # common scale from the requested total; balconies keep their share, every
    # floor gets the same indoor area (one shared footprint), the stair core
    # keeps its size
    s_all = area / sum(r.target_area for r in rooms)
    for r in rooms:
        if r.type == "balcony":
            r.target_area = round(r.target_area * s_all, 2)
    per_floor = (area - sum(r.target_area for r in rooms if r.type == "balcony")) / storeys
    for f in range(storeys):
        fl = [r for r in rooms if r.floor == f and r.type not in ("balcony", "stair")]
        fixed = sum(r.target_area for r in rooms if r.floor == f and r.type == "stair")
        k = max(per_floor - fixed, 1.0) / max(sum(r.target_area for r in fl), 1e-9)
        for r in fl:
            r.target_area = round(max(r.target_area * k, 0.5), 2)
    # adjacency requirements: explicit pairs from the brief + circulation hub
    ids_by_type: dict[tuple[str, int], list[str]] = {}
    for r in rooms:
        ids_by_type.setdefault((r.type, r.floor), []).append(r.id)
    adj = []
    for ta, tb in d.get("adjacency_types", []):
        for f in range(storeys):  # first floor that has both types
            if (ta, f) in ids_by_type and (tb, f) in ids_by_type:
                pair = (ids_by_type[(ta, f)][0], ids_by_type[(tb, f)][0])
                if pair not in adj:
                    adj.append(pair)
                break
    for pa, pb in d.get("adjacency", []):
        adj.append((pa, pb))
    return Spec(rooms=rooms, adjacency=adj, total_area=round(sum(r.target_area for r in rooms), 2),
                entrance=d.get("entrance") or "S", boundary=boundary, storeys=storeys)


def default_boundary(spec: Spec, seed: int = 0) -> list[tuple[float, float]]:
    """Rectangular footprint from the total area, random aspect ratio
    (Section 3.1.4; also a source of diversity between candidates)."""
    rng = random.Random(seed)
    gross = spec.floor_built_area() * 1.12  # walls; balconies sit outside the footprint; one footprint for all floors
    ar = rng.uniform(1.0, 1.6)
    w = math.sqrt(gross * ar)
    h = gross / w
    if rng.random() < 0.5:
        w, h = h, w
    return [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]


def parse(brief: str, boundary=None, backend: str = "rules", cfg: dict | None = None, max_retries: int = 2) -> Spec:
    if backend == "rules":
        try:
            return spec_from_dict(parse_brief_dict(brief), boundary)
        except ValidationError as e:
            raise ParseError(str(e)) from e
    from fpa.parser.llm import llm_parse, make_llm

    key = (backend, repr((cfg or {}).get("parser", {}).get(backend)))
    if key not in _MODELS:  # load a model once per process (the API calls parse per job)
        _MODELS.clear()
        _MODELS[key] = make_llm(backend, cfg or {})
    return llm_parse(_MODELS[key], brief, boundary, max_retries=max_retries)


_MODELS: dict = {}
