"""Stair class in the data pipeline, wall hints / upper-floor mode in the
training examples, and the SLM data generator and scoring."""
import json
import random

import numpy as np
from shapely.geometry import MultiLineString, Polygon, box

from fpa.generator.dataset import example
from fpa.palette import COLORS, IDX, NAMES, ROOM_IDX, snap
from fpa.parser.briefgen import FIELDS, Target, field_ok, normalize, spec_to_raw, target_from_spec, write_brief
from fpa.parser.parse import parse
from fpa.preprocessing.derive import derive_spec, make_briefs
from fpa.preprocessing.rasterize import Canvas, render_plan


def test_stair_class_is_last_and_separable():
    assert NAMES[-1] == "stair" and IDX["stair"] in ROOM_IDX
    d = np.sqrt(((COLORS[:-1].astype(int) - COLORS[-1].astype(int)) ** 2).sum(1))
    assert d.min() > 100
    img = np.tile(COLORS[IDX["stair"]], (4, 4, 1)).astype(int) + 20  # survives a colour shift
    assert (snap(np.clip(img, 0, 255).astype(np.uint8)) == IDX["stair"]).all()


def _toy_plan():
    """6 x 8 m: living | bedroom, a stair core and a hall."""
    rooms = [("living", box(-3, -4, 0, 1)), ("bedroom", box(0, -4, 3, 1)), ("stair", box(0.5, 1.5, 2.8, 3.8)),
             ("circulation", box(-3, 1, 0.5, 4))]
    walls = box(-3.1, -4.1, 3.1, 4.1).difference(box(-2.9, -3.9, 2.9, 3.9))
    plan = {"id": 1, "footprint": box(-3, -4, 3, 4), "rooms": rooms, "wall": walls, "door": Polygon(), "window": Polygon(),
            "front_door": box(-2.0, 3.85, -1.0, 4.1), "wall_depth_m": 0.2,
            "hints": MultiLineString([[(0, -4), (0, 1)], [(-3, 1), (3, 1)]])}
    plan["spec"] = derive_spec(plan)
    plan["briefs"] = make_briefs(plan["spec"], 2, 0)
    return plan


def test_stair_in_spec_and_brief():
    p = _toy_plan()
    assert p["spec"].counts().get("stair") == 1
    assert any("stair" in b for b in p["briefs"])


def test_render_keeps_room_inside_closed_wall_ring():
    # the closed ring of wall used to clear its hole to background (I-22)
    p = _toy_plan()
    cv = Canvas(256, 20.0)
    lab = render_plan(p, cv)
    x, y = np.round(cv.to_px(np.array([1.5, -1.0]))).astype(int)
    assert lab[y, x] == IDX["bedroom"]


def test_example_upper_mode_and_hints():
    p = _toy_plan()
    cv = Canvas(256, 256 / 25.6)
    up = example(p, cv, random.Random(0), train=True, p_hints=1.0, keep_hint=1.0, p_upper=1.0)
    assert "upper floor" in up["prompt"] and "entrance" not in up["prompt"]
    assert (up["target"] == COLORS[IDX["front_door"]]).all(-1).sum() == 0  # front door drawn as wall
    assert (up["cond"] == COLORS[IDX["stair"]]).all(-1).sum() > 50  # stair core in the conditioning
    assert (up["cond"] == (40, 40, 40)).all(-1).sum() > 0  # wall hints
    ground = example(p, cv, random.Random(0), train=True, p_hints=0.0, p_upper=0.0)
    assert (ground["target"] == COLORS[IDX["front_door"]]).all(-1).sum() > 0
    assert (ground["cond"] == (40, 40, 40)).all(-1).sum() == 0


def test_briefgen_targets_and_scoring():
    spec = _toy_plan()["spec"]
    rng = random.Random(1)
    for pool in ("train", "heldout"):
        for _ in range(20):
            t = target_from_spec(spec, rng)
            b = write_brief(t, rng, pool)
            assert isinstance(b, str) and len(b) > 30
            g = normalize(json.loads(t.json()))
            assert field_ok("bedroom", g, g) and all(field_ok(f, g, g) for f in FIELDS)
    # the rule parser reads the training wordings correctly
    rng = random.Random(3)
    ok = 0
    for _ in range(30):
        t = target_from_spec(spec, rng)
        b = write_brief(t, rng, "train", noise=False)
        pred, gold = normalize(spec_to_raw(parse(b))), normalize(json.loads(t.json()))
        ok += all(field_ok(f, pred, gold) for f in FIELDS)
    assert ok >= 27


def test_target_json_is_compact_and_valid():
    t = Target(counts={"bedroom": 2, "bathroom": 1, "storage": 0}, area=80.0, entrance="N", storeys=2,
               adjacency_types=[["kitchen", "living"]])
    d = json.loads(t.json())
    assert d["counts"] == {"bathroom": 1, "bedroom": 2} and d["storeys"] == 2 and " " not in t.json()


def test_slm_training_masks_the_prompt(tmp_path):
    """Only the answer (JSON + end token) is trained on."""
    import importlib.util

    import pytest

    for mod in ("tokenizers", "transformers"):  # GPU/training requirements, not needed on a CPU-only setup
        if importlib.util.find_spec(mod) is None:
            pytest.skip(f"{mod} not installed (pip install -r requirements-gpu.txt)")
    import sys
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("train_slm", Path(__file__).resolve().parents[2] / "scripts" / "train_slm.py")
    ts = importlib.util.module_from_spec(spec)
    sys.modules["train_slm"] = ts
    spec.loader.exec_module(ts)
    row = {"messages": [{"role": "system", "content": "Convert."}, {"role": "user", "content": "two bed flat, 70 m2"},
                        {"role": "assistant", "content": '{"counts":{"bedroom":2}}'}]}
    tok = ts.tiny_tokenizer([m["content"] for m in row["messages"]] * 50, tmp_path)
    ids, labels = ts.encode(tok, row, 512)
    kept = [i for i, lab in zip(ids, labels) if lab != -100]
    assert tok.decode(kept) == '{"counts":{"bedroom":2}}<|im_end|>'
    assert labels[: len(ids) - len(kept)] == [-100] * (len(ids) - len(kept))
