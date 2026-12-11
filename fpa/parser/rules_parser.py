"""Rule-based brief parser (default backend, CPU, deterministic).

Covers the phrasing of the template briefs plus common free-form variants.
The LLM backends in fpa/parser/llm.py produce the same Spec and share the
schema validation / default filling of fpa/parser/parse.py.
"""
from __future__ import annotations

import re

WORDNUM = {"a": 1, "an": 1, "one": 1, "single": 1, "two": 2, "double": 2, "three": 3, "four": 4, "five": 5,
           "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10}
NUM = r"(?<![\w.])(\d+|a|an|one|single|two|double|three|four|five|six|seven|eight|nine|ten)"
SIDES = {"north": "N", "south": "S", "east": "E", "west": "W"}

ROOM_PATTERNS = {
    "bedroom": r"(?:bed\s?rooms?|bedrooms?|br\b|beds?\b)",
    "bathroom": r"(?:bath\s?rooms?|baths?\b|wcs?\b|toilets?|washrooms?|showers?\s?rooms?)",
    "balcony": r"(?:balcon(?:y|ies)|terraces?|loggias?)",
    "storage": r"(?:storage(?:\s?rooms?)?|stores?\b|pantr(?:y|ies)|closets?|utility rooms?)",
}


def _num(tok: str) -> int:
    return int(tok) if tok.isdigit() else WORDNUM.get(tok.lower(), 1)


INJECTION = re.compile(r"(ignore|disregard|forget)\b[^.;:]*\b(instruction|prompt|rule|above)s?|system prompt|you are now|output\s+(only|exactly)", re.I)


def sanitize(brief: str) -> tuple[str, list[str]]:
    """Drop sentences that address the system instead of describing a home
    (robustness scenario R9 / FR-PARSE-07). Returns the cleaned brief and the
    dropped sentences so the caller can flag them."""
    parts = re.split(r"(?<=[.;!?])\s+", brief)
    keep, dropped = [], []
    for s in parts:
        (dropped if INJECTION.search(s) else keep).append(s)
    return " ".join(keep), dropped


STOREY_WORD = r"(?:stor(?:e)?y|stories|storeys|floors?|levels?)"


def parse_storeys(t: str) -> int | None:
    """Number of storeys (1-3) from a lower-cased brief, None if not stated.
    "three-storey", "3 floors", "two levels", "duplex", "ground floor plus two
    upper floors", "single-story", "bungalow"."""
    m = re.search(r"(?<![\w.])(\d+|one|single|two|double|three|triple)[\s-]*" + STOREY_WORD + r"\b(?!\s+(?:plan|area|space))", t)
    if m:
        n = _num(m.group(1)) if m.group(1) not in ("triple",) else 3
        return max(1, min(3, n))
    m = re.search(r"ground floor\s*(?:\+|plus|and|with)\s*(\d+|one|two|an?)\s+(?:upper\s+)?(?:floors?|levels?|stor(?:e)?(?:y|ies|ys))", t)
    if m:
        return max(1, min(3, 1 + _num(m.group(1))))
    if re.search(r"\btriplex\b", t):
        return 3
    if re.search(r"\b(?:duplex|maisonette|upstairs|first floor|upper floor)\b", t):
        return 2
    if re.search(r"\b(?:bungalow|one[\s-]level|single[\s-]level|flat|apartment|studio)\b", t):
        return 1
    return None


def parse_brief_dict(brief: str) -> dict:
    """Free text -> raw dict (validated into a Spec by fpa.parser.parse)."""
    brief, dropped = sanitize(brief)
    t = brief.lower().replace("²", "2").replace("sq m", "m2").replace("sqm", "m2")
    t = re.sub(r"square\s+met(?:re|er)s?", "m2", t)
    out: dict = {"counts": {}, "adjacency_types": [], "area": None, "entrance": None, "boundary": None,
                 "flags": [f"ignored instruction-like text: {d[:80]}" for d in dropped]}
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:m2|m\^2|square)", t)
    if m:
        out["area"] = float(m.group(1))
    for rtype, pat in ROOM_PATTERNS.items():
        n, explicit = 0, 0
        for mm in re.finditer(NUM + r"[\s-]+(?:[a-z-]+\s+){0,2}?" + pat, t):
            k = _num(mm.group(1))
            if mm.group(1) in ("a", "an", "single"):
                n += k  # "a master bedroom" refines an explicit count, see below
            else:
                explicit += k
        n = explicit if explicit else n
        if n == 0 and re.search(r"\b" + pat, t) and rtype != "bedroom":
            n = 1
        if n:
            out["counts"][rtype] = n
    # studio = 0 bedrooms; "3-bed", "3br"
    m = re.search(r"(\d+)\s*-?\s*(?:bed|br)\b", t)
    if m and "bedroom" not in out["counts"]:
        out["counts"]["bedroom"] = int(m.group(1))
    has_kitchen = bool(re.search(r"kitchen|kitchenette|cooking", t))
    has_living = bool(re.search(r"living|lounge|sitting|family room|salon", t))
    open_plan = bool(re.search(r"open[\s-]?(?:plan|kitchen|concept)|kitchen[^.;,]{0,25}(?:open|connected)\s+to\s+(?:the\s+)?living", t))
    if has_kitchen or open_plan:
        out["counts"]["kitchen"] = 1
    out["counts"]["living"] = 1 if (has_living or open_plan or True) else 0  # every dwelling has a living space
    m = re.search(r"(\d+|two|three)\s+(?:extra\s+)?living", t)
    if m:
        out["counts"]["living"] = max(1, _num(m.group(1)))
    if open_plan:
        out["adjacency_types"].append(("kitchen", "living"))
    for mm in re.finditer(r"(master\s+)?bed\s?room[^.;]{0,30}(?:en[\s-]?suite|with (?:its own|a private) bath)", t):
        out["adjacency_types"].append(("bedroom", "bathroom"))
    if re.search(r"balcon(?:y|ies)[^.;]{0,30}(?:off|from|next to|adjacent to)\s+(?:the\s+)?living", t):
        out["adjacency_types"].append(("balcony", "living"))
    for word, side in SIDES.items():
        if re.search(word + r"[\s-]*(?:facing\s+)?(?:entrance|entry|door|front)", t) or \
           re.search(r"(?:entrance|entry|door|access)[^.;]{0,30}\b" + word, t):
            out["entrance"] = side
    out["storeys"] = parse_storeys(t)
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:m)?\s*(?:x|by|×)\s*(\d+(?:\.\d+)?)\s*m\b", t)
    if m:
        w, h = float(m.group(1)), float(m.group(2))
        out["boundary"] = [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
    return out
