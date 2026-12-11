"""Multi-storey homes: spec, parser, stacked generation, vertical check,
3D stacking, IFC storeys, and editing re-checks."""
import numpy as np
import pytest
from shapely.geometry import Polygon

from fpa.building import floor_context, run_building, stack_designate, validate_floors
from fpa.generator.conditioning import Conditioning, place_stair, render_condition
from fpa.generator.procedural import ProceduralGenerator
from fpa.geometry.rules import check_vertical, stair_of, validate
from fpa.palette import COLORS, IDX
from fpa.parser.parse import parse
from fpa.parser.rules_parser import parse_storeys
from fpa.schema import RoomReq, Spec, VRoom, VWall

from conftest import rect

TWO = "A two-storey 150 m² house with three bedrooms, two bathrooms, an open-plan kitchen and living area, entrance from the east."
THREE = "A three-storey 240 m² home with four bedrooms, three bathrooms, an open-plan kitchen and living area, two balconies and a south entrance."


@pytest.mark.parametrize("text,n", [("a three-storey house", 3), ("3 floors", 3), ("two levels", 2), ("duplex flat", 2),
                                    ("ground floor plus two upper floors", 3), ("single-story home", 1),
                                    ("a 120 m2 floor area", None), ("floor plan with 2 bedrooms", None), ("4-storey", 3)])
def test_parse_storeys(text, n):
    assert parse_storeys(text) == n


def test_multi_storey_spec_split():
    s = parse(THREE)
    assert s.storeys == 3
    for k in range(3):
        rooms = [r for r in s.rooms if r.floor == k]
        assert sum(r.type == "stair" for r in rooms) == 1
        assert sum(r.type == "circulation" for r in rooms) == 1
    assert {r.floor for r in s.rooms if r.type in ("living", "kitchen")} == {0}
    assert all(r.floor > 0 for r in s.rooms if r.type == "bedroom")
    per = [sum(r.target_area for r in s.rooms if r.floor == k and r.type != "balcony") for k in range(3)]
    assert max(per) - min(per) < 0.5  # one shared footprint: floors balanced
    assert abs(s.total_area - 240) < 0.5
    assert abs(s.floor_spec(1).total_area - sum(r.target_area for r in s.rooms if r.floor == 1)) < 0.05


def test_spec_rejects_bad_storeys():
    rooms = [RoomReq(id="living_1", type="living", target_area=20), RoomReq(id="bedroom_1", type="bedroom", target_area=12, floor=1)]
    with pytest.raises(ValueError):
        Spec(rooms=rooms, total_area=32, storeys=2)  # no stair core
    rooms += [RoomReq(id="stair_1", type="stair", target_area=6), RoomReq(id="stair_2", type="stair", target_area=6, floor=1)]
    Spec(rooms=rooms, total_area=44, storeys=2)
    with pytest.raises(ValueError):
        Spec(rooms=rooms, total_area=44, storeys=2, adjacency=[("living_1", "bedroom_1")])  # across floors
    with pytest.raises(ValueError):
        Spec(rooms=rooms, total_area=44, storeys=1)  # room on floor 1 of a one-storey home


@pytest.mark.parametrize("brief,n", [(TWO, 2), (THREE, 3)])
def test_stacked_building_is_validated_and_aligned(brief, n, cfg):
    res = run_building(parse(brief), ProceduralGenerator(), cfg, seed=0)
    b = res.candidates[0]
    assert res.ok and b.valid and len(b.floors) == n
    plans = b.plans
    for k in range(1, n):
        a, c = Polygon(stair_of(plans[k]).polygon), Polygon(stair_of(plans[k - 1]).polygon)
        assert a.intersection(c).area / a.union(c).area >= cfg["rules"].get("stair_iou_min", 0.7)
        assert plans[k].entrance_room == stair_of(plans[k]).id  # upper floors are reached by the stair
        assert not any(o.type == "front_door" for o in plans[k].openings)
        fa, fb = Polygon(plans[k].footprint), Polygon(plans[k - 1].footprint)
        assert fa.symmetric_difference(fb).area < 0.05 * fb.area
    assert b.report.valid and b.report.metrics["storeys"] == n


def _upper(lower):
    """Copy of a validated floor as the floor above it."""
    return lower.model_copy(deep=True, update={"entrance_room": stair_of(lower).id,
                                               "openings": [o for o in lower.openings if o.type != "front_door"]})


@pytest.fixture(scope="module")
def two_floors(cfg):
    b = run_building(parse(TWO), ProceduralGenerator(), cfg, seed=0).candidates[0]
    assert b.valid
    return b.plans


def test_vertical_check(two_floors, cfg):
    lower = two_floors[0]
    up = _upper(lower)
    assert check_vertical(up, cfg["rules"], lower) == []
    # stair core moved away from the one below
    moved = up.model_copy(deep=True)
    st = next(r for r in moved.rooms if r.type == "stair")
    bed = next(r for r in moved.rooms if r.type != "stair" and r.type != "circulation")
    st.type, bed.type = bed.type, "stair"
    assert any(v.rule == "vertical" and "stair" in v.message for v in check_vertical(moved, cfg["rules"], lower))
    # no stair at all
    nost = up.model_copy(deep=True, update={"rooms": [r for r in up.rooms if r.type != "stair"]})
    assert any(v.rule == "vertical" for v in check_vertical(nost, cfg["rules"], lower))
    # bigger footprint than the floor below
    x0, y0, x1, y1 = Polygon(lower.footprint).bounds
    over = up.model_copy(deep=True, update={"footprint": rect(x0, y0, x1 + 2, y1)})
    assert any("overhang" in v.message for v in check_vertical(over, cfg["rules"], lower))
    # a bearing wall with nothing below it
    x = (x0 + x1) / 2 + 0.37
    extra = up.model_copy(deep=True, update={"walls": up.walls + [VWall(a=(x, y0), b=(x, y1), exterior=False, bearing=True, thickness=0.2)]})
    assert any("no wall below" in v.message for v in check_vertical(extra, cfg["rules"], lower))
    # ... which stacking turns into a partition
    fixed, n = stack_designate(extra, lower, cfg["rules"])
    assert n >= 1 and not any("no wall below" in v.message for v in check_vertical(fixed, cfg["rules"], lower))


def test_ground_floor_needs_a_stair(two_room_plan, cfg):
    assert any(v.rule == "vertical" for v in validate(two_room_plan, cfg["rules"], multi=True).violations)
    assert validate(two_room_plan, cfg["rules"]).valid  # single storey: no stair needed


def test_conditioning_upper_floor(two_floors, canvas, cfg):
    spec = parse(TWO)
    ctx = floor_context(two_floors[0], 1)
    cond = Conditioning(spec=spec.floor_spec(1), boundary=ctx.footprint, stair=ctx.stair, hints=ctx.hints,
                        entrance_mark=False, level=1)
    img = render_condition(cond, canvas)
    assert (img == COLORS[IDX["stair"]]).all(-1).sum() > 100
    assert (img == COLORS[IDX["front_door"]]).all(-1).sum() == 0
    assert (img == (40, 40, 40)).all(-1).sum() > 0 or not ctx.hints
    assert "upper floor" in cond.prompt() and "entrance" not in cond.prompt()


def test_place_stair_inside_footprint():
    b = [(-5, -4), (5, -4), (5, 4), (-5, 4)]
    for side in "NESW":
        st = Polygon(place_stair(b, side, seed=3))
        assert Polygon(b).contains(st) and abs(st.area - 2.3 * 2.7) < 0.01


def test_3d_and_ifc_storeys(cfg, tmp_path):
    from fpa.export.exporters import check_exports, export_dxf, export_ifc, export_mesh, ifcopenshell_available
    from fpa.threed.extrude import SLAB, extrude_building

    b = run_building(parse(THREE), ProceduralGenerator(), cfg, seed=0).candidates[0]
    scene = extrude_building(b.plans, cfg["rules"])
    assert list(scene.geometry) == ["floor_0", "floor_1", "floor_2"]
    H = cfg["rules"]["storey_height_m"]
    for k in range(3):
        lo, hi = scene.geometry[f"floor_{k}"].bounds[:, 1]
        assert abs(lo - (k * (H + SLAB) - SLAB)) < 1e-6 and hi > k * (H + SLAB) + H - 0.01
    paths = {"obj": export_mesh(scene, tmp_path / "b.obj"), "dxf": export_dxf(b.plans, tmp_path / "b.dxf"),
             "ifc": export_ifc(b.plans, tmp_path / "b.ifc", cfg["rules"])}
    chk = check_exports(paths)
    assert chk["ifc_ok"] and chk["ifc_storeys"] == 3 and chk["ifc_slabs"] == 3 and chk["ifc_stairs"] == 2
    assert chk["dxf_errors"] == 0 and chk["obj_ok"]
    if ifcopenshell_available():
        import ifcopenshell
        import ifcopenshell.validate

        f = ifcopenshell.open(str(paths["ifc"]))
        logger = ifcopenshell.validate.json_logger()
        ifcopenshell.validate.validate(f, logger)
        assert not logger.statements, logger.statements[:3]
        assert sorted(s.Elevation for s in f.by_type("IfcBuildingStorey")) == pytest.approx([0, H + SLAB, 2 * (H + SLAB)])


def test_edit_revalidates(two_floors, cfg):
    """Moving the upper floor's corridor wall off the wall below turns it into
    a partition; the span check then fails on that floor."""
    spec = parse(TWO)
    res = validate_floors(list(two_floors), spec, cfg)
    assert res["report"].valid
    up = two_floors[1].model_copy(deep=True)
    lower = two_floors[0]
    sup = [w for w in up.walls if w.bearing and not w.exterior]
    w = max(sup, key=lambda q: np.hypot(q.b[0] - q.a[0], q.b[1] - q.a[1]))
    horiz = abs(w.a[1] - w.b[1]) < 1e-6
    c, d = (w.a[1], 0.9) if horiz else (w.a[0], 0.9)
    k = 1 if horiz else 0
    for q in up.walls:
        for p in ("a", "b"):
            pt = list(getattr(q, p))
            if abs(pt[k] - c) < 0.02:
                pt[k] = c + d
                setattr(q, p, tuple(pt))
    for r in up.rooms:
        r.polygon = [tuple(c + d if (i == k and abs(v - c) < 0.02) else v for i, v in enumerate(p)) for p in r.polygon]
    res = validate_floors([lower, up], spec, cfg)
    assert not res["report"].valid
    assert any(v.floor == 1 for v in res["report"].violations)
    assert res["reports"][0].valid  # the ground floor is untouched


def test_stair_room_area_rule(cfg):
    from fpa.geometry.rules import check_room_size
    from fpa.schema import VectorPlan

    p = VectorPlan(footprint=rect(0, 0, 4, 4), rooms=[VRoom(id="stair_1", type="stair", polygon=rect(0, 0, 1, 2), area=1.6)],
                   walls=[], openings=[])
    assert any(v.room == "stair_1" for v in check_room_size(p, cfg["rules"]))
