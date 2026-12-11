"""Rule engine on hand-built plans with known outcomes (FR-VAL-05..11)."""
from conftest import rect

from fpa.geometry.rules import room_width, span_of, validate
from fpa.schema import VRoom, VWall
from shapely.geometry import Polygon


def test_valid_plan_passes(two_room_plan, cfg):
    rep = validate(two_room_plan, cfg["rules"])
    assert rep.valid, rep.violations


def test_span_detected_when_bearing_wall_removed(two_room_plan, cfg):
    p = two_room_plan.model_copy(deep=True)
    p.footprint = rect(0, 0, 12, 6)
    p.walls = [VWall(a=(0, 0), b=(12, 0), exterior=True, bearing=True, thickness=0.25),
               VWall(a=(12, 0), b=(12, 6), exterior=True, bearing=True, thickness=0.25),
               VWall(a=(12, 6), b=(0, 6), exterior=True, bearing=True, thickness=0.25),
               VWall(a=(0, 6), b=(0, 0), exterior=True, bearing=True, thickness=0.25)]
    rep = validate(p, cfg["rules"])
    assert any(v.rule == "span" and v.measured > 5.0 for v in rep.violations)


def test_span_equals_short_side_for_rectangles():
    assert abs(span_of(Polygon(rect(0, 0, 7, 4))) - 4.0) < 0.05


def test_span_of_l_shape_is_arm_width():
    L = Polygon([(0, 0), (8, 0), (8, 3), (3, 3), (3, 8), (0, 8)])
    assert span_of(L) < 4.5  # the bounding-box short side would be 8 m


def test_small_room_detected(two_room_plan, cfg):
    p = two_room_plan.model_copy(deep=True)
    p.rooms[0] = VRoom(id="bedroom_1", type="bedroom", polygon=rect(0, 0, 2, 2), area=3.2)
    rep = validate(p, cfg["rules"])
    assert {"room_area", "room_width"} <= {v.rule for v in rep.violations}


def test_room_width_measures_clear_width():
    assert abs(room_width(Polygon(rect(0, 0, 3, 5))) - (3 - 0.22)) < 0.05


def test_isolated_room_detected(two_room_plan, cfg):
    p = two_room_plan.model_copy(deep=True)
    p.openings = [o for o in p.openings if o.type != "door"]
    rep = validate(p, cfg["rules"])
    assert any(v.rule == "egress" and v.room == "bedroom_1" for v in rep.violations)


def test_missing_entrance_detected(two_room_plan, cfg):
    p = two_room_plan.model_copy(deep=True)
    p.entrance_room = None
    assert any(v.rule == "egress" for v in validate(p, cfg["rules"]).violations)


def test_free_standing_wall_detected(two_room_plan, cfg):
    p = two_room_plan.model_copy(deep=True)
    p.walls[-1] = VWall(a=(4, 0), b=(4, 2.6), exterior=False, bearing=False, thickness=0.1)
    p.walls.append(VWall(a=(5.5, 1.0), b=(5.5, 3.5), exterior=False, bearing=False, thickness=0.1))
    assert any(v.rule == "load_path" for v in validate(p, cfg["rules"]).violations)


def test_open_exterior_ring_detected(two_room_plan, cfg):
    p = two_room_plan.model_copy(deep=True)
    p.walls = [w for w in p.walls if not (w.exterior and w.a == (8, 0))]
    assert any(v.rule == "load_path" for v in validate(p, cfg["rules"]).violations)


def test_thresholds_come_from_config(two_room_plan, cfg):
    strict = {**cfg["rules"], "min_area_habitable_m2": 20.0}
    assert not validate(two_room_plan, strict).valid
