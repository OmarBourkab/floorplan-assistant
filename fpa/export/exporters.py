"""Export layer (WBS 5.4, FR-EXP-01..06): DXF (ezdxf), OBJ/GLB (trimesh),
IFC4 (IfcOpenShell, ISO 16739-1:2018). Plan y points south; DXF and IFC use
y north, so y is negated on export. Units: metres."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import trimesh
from shapely.geometry import LineString, Polygon

from fpa.schema import VectorPlan

ROOM_ACI = {"living": 30, "bedroom": 140, "kitchen": 94, "bathroom": 212, "balcony": 50, "storage": 200, "circulation": 8, "stair": 3}
FLOOR_NAMES = ["GROUND FLOOR", "FIRST FLOOR", "SECOND FLOOR"]


def _f(p):  # plan -> north-up
    return (float(p[0]), float(-p[1]))


def wall_outline(a, b, t) -> Polygon:
    return LineString([a, b]).buffer(t / 2, cap_style=2)


def export_dxf(plan, path: str | Path, meta: dict | None = None) -> Path:
    """One plan, or a list (one per storey): the storeys are laid out side by
    side in model space (3 m apart, ground floor on the left), each with a
    title; layers are shared."""
    import ezdxf

    floors = plan if isinstance(plan, (list, tuple)) else [plan]
    doc = ezdxf.new("R2018", setup=True)
    doc.units = ezdxf.units.M
    doc.header["$INSUNITS"] = 6
    for name, color in (("WALLS", 7), ("ROOMS", 3), ("OPENINGS", 1), ("TEXT", 2), ("FOOTPRINT", 8), ("STAIR", 3)):
        doc.layers.add(name, color=color)
    msp = doc.modelspace()
    dx = 0.0
    for k, fl in enumerate(floors):
        xs = [p[0] for p in fl.footprint] + [p[0] for r in fl.rooms for p in r.polygon]
        off = dx - min(xs)
        F = lambda p, off=off: (float(p[0]) + off, float(-p[1]))
        _dxf_floor(msp, fl, F)
        if len(floors) > 1:
            ys = [p[1] for p in fl.footprint] + [p[1] for r in fl.rooms for p in r.polygon]
            msp.add_text(FLOOR_NAMES[k] if k < len(FLOOR_NAMES) else f"FLOOR {k}", height=0.4,
                         dxfattribs={"layer": "TEXT"}).set_placement((dx, -min(ys) + 1.0))
        dx += (max(xs) - min(xs)) + 3.0
    if meta:
        doc.header["$PROJECTNAME"] = str(meta.get("run_id", ""))[:60]
    path = Path(path)
    doc.saveas(path)
    return path


def _dxf_floor(msp, plan: VectorPlan, F) -> None:
    import ezdxf

    msp.add_lwpolyline([F(p) for p in plan.footprint], close=True, dxfattribs={"layer": "FOOTPRINT"})
    for w in plan.walls:
        poly = wall_outline(w.a, w.b, w.thickness)
        msp.add_lwpolyline([F(p) for p in list(poly.exterior.coords)[:-1]], close=True,
                           dxfattribs={"layer": "WALLS"})
    for r in plan.rooms:
        msp.add_lwpolyline([F(p) for p in r.polygon], close=True,
                           dxfattribs={"layer": "STAIR" if r.type == "stair" else "ROOMS", "color": ROOM_ACI.get(r.type, 7)})
        c = Polygon(r.polygon).representative_point()
        msp.add_text(f"{r.id} {r.area:.1f} m2", height=0.25, dxfattribs={"layer": "TEXT"}).set_placement(F((c.x, c.y)), align=ezdxf.enums.TextEntityAlignment.MIDDLE_CENTER)
        if r.type == "stair":  # diagonal cross: stair symbol
            x0, y0, x1, y1 = Polygon(r.polygon).bounds
            msp.add_line(F((x0, y0)), F((x1, y1)), dxfattribs={"layer": "STAIR"})
            msp.add_line(F((x0, y1)), F((x1, y0)), dxfattribs={"layer": "STAIR"})
    for o in plan.openings:
        if o.type == "open":
            continue
        cx, cy = o.center
        h = o.width / 2
        a, b = ((cx - h, cy), (cx + h, cy)) if o.axis == "h" else ((cx, cy - h), (cx, cy + h))
        msp.add_line(F(a), F(b), dxfattribs={"layer": "OPENINGS", "color": 1 if "door" in o.type else 5})
        if "door" in o.type:  # door swing arc
            start = 0 if o.axis == "h" else 90
            msp.add_arc(F(a), radius=o.width, start_angle=start, end_angle=start + 90, dxfattribs={"layer": "OPENINGS"})


def export_mesh(mesh: trimesh.Trimesh, path: str | Path) -> Path:
    path = Path(path)
    mesh.export(path)
    return path


def ifcopenshell_available() -> bool:
    try:
        import ifcopenshell  # noqa: F401  (loads the compiled wrapper)

        return True
    except Exception:  # ImportError, or a DLL blocked by Windows Application Control
        return False


def export_ifc(plan, path: str | Path, rules: dict, meta: dict | None = None, backend: str = "auto") -> Path:
    """IFC4 export with IfcOpenShell; falls back to the pure-Python writer
    (fpa/export/ifc_writer.py) when the compiled library cannot be loaded.
    A list of plans (several storeys) always uses the pure-Python writer,
    which writes storeys, slab openings and stairs; its output is checked
    with IfcOpenShell's validator in the tests."""
    if isinstance(plan, (list, tuple)):
        if len(plan) == 1:
            plan = plan[0]
        else:
            from fpa.export.ifc_writer import write_ifc

            return write_ifc(list(plan), path, rules, meta, flip=_f)
    if backend == "python" or (backend == "auto" and not ifcopenshell_available()):
        from fpa.export.ifc_writer import write_ifc

        return write_ifc(plan, path, rules, meta, flip=_f)
    return _export_ifc_ifcopenshell(plan, path, rules, meta)


def _export_ifc_ifcopenshell(plan: VectorPlan, path: str | Path, rules: dict, meta: dict | None = None) -> Path:
    import ifcopenshell
    import ifcopenshell.api.aggregate as agg
    import ifcopenshell.api.context as ctx
    import ifcopenshell.api.geometry as geo
    import ifcopenshell.api.project as proj
    import ifcopenshell.api.root as root
    import ifcopenshell.api.spatial as spatial
    import ifcopenshell.api.unit as unit

    H = rules["storey_height_m"]
    f = proj.create_file(version="IFC4")
    project = root.create_entity(f, ifc_class="IfcProject", name=(meta or {}).get("run_id", "Floor plan assistant"))
    unit.assign_unit(f)
    model = ctx.add_context(f, context_type="Model")
    body = ctx.add_context(f, context_type="Model", context_identifier="Body", target_view="MODEL_VIEW", parent=model)
    site = root.create_entity(f, ifc_class="IfcSite", name="Site")
    building = root.create_entity(f, ifc_class="IfcBuilding", name="Building")
    storey = root.create_entity(f, ifc_class="IfcBuildingStorey", name="Ground floor")
    agg.assign_object(f, products=[site], relating_object=project)
    agg.assign_object(f, products=[building], relating_object=site)
    agg.assign_object(f, products=[storey], relating_object=building)

    def place(product, x, y, angle=0.0, z=0.0):
        m = np.eye(4)
        m[0, 0], m[0, 1], m[1, 0], m[1, 1] = math.cos(angle), -math.sin(angle), math.sin(angle), math.cos(angle)
        m[:3, 3] = (x, y, z)
        geo.edit_object_placement(f, product=product, matrix=m)

    for i, w in enumerate(plan.walls):
        (x0, y0), (x1, y1) = _f(w.a), _f(w.b)
        L = math.hypot(x1 - x0, y1 - y0)
        if L < 0.05:
            continue
        wall = root.create_entity(f, ifc_class="IfcWall", name=f"{'EXT' if w.exterior else ('BRG' if w.bearing else 'PRT')}-{i}")
        rep = geo.add_wall_representation(f, context=body, length=L, height=H, thickness=w.thickness, offset=-w.thickness / 2)
        geo.assign_representation(f, product=wall, representation=rep)
        place(wall, x0, y0, math.atan2(y1 - y0, x1 - x0))
        spatial.assign_container(f, products=[wall], relating_structure=storey)
    slab = root.create_entity(f, ifc_class="IfcSlab", name="Ground slab", predefined_type="FLOOR")
    rep = geo.add_slab_representation(f, context=body, depth=0.2, polyline=[_f(p) for p in plan.footprint])
    geo.assign_representation(f, product=slab, representation=rep)
    place(slab, 0.0, 0.0, z=-0.2)
    spatial.assign_container(f, products=[slab], relating_structure=storey)
    for r in plan.rooms:
        sp = root.create_entity(f, ifc_class="IfcSpace", name=r.id)
        sp.LongName = f"{r.type} {r.area:.1f} m2"
        rep = geo.add_slab_representation(f, context=body, depth=H, polyline=[_f(p) for p in r.polygon])
        geo.assign_representation(f, product=sp, representation=rep)
        place(sp, 0.0, 0.0)
        agg.assign_object(f, products=[sp], relating_object=storey)
    path = Path(path)
    f.write(str(path))
    return path


def check_exports(paths: dict) -> dict:
    """Automated validity checks (contract test T5)."""
    import ezdxf

    out = {}
    if "dxf" in paths:
        doc = ezdxf.readfile(paths["dxf"])
        auditor = doc.audit()
        out["dxf_errors"] = len(auditor.errors)
        out["dxf_entities"] = len(doc.modelspace())
    if "obj" in paths:
        m = trimesh.load(paths["obj"], force="mesh")
        out["obj_faces"] = int(len(m.faces))
        out["obj_ok"] = bool(len(m.faces) > 0 and np.isfinite(m.vertices).all())
    if "ifc" in paths:
        if ifcopenshell_available():
            import ifcopenshell

            f = ifcopenshell.open(str(paths["ifc"]))
            out["ifc_walls"] = len(f.by_type("IfcWall"))
            out["ifc_spaces"] = len(f.by_type("IfcSpace"))
            out["ifc_slabs"] = len(f.by_type("IfcSlab"))
            out["ifc_storeys"] = len(f.by_type("IfcBuildingStorey"))
            out["ifc_stairs"] = len(f.by_type("IfcStair"))
            out["ifc_ok"] = out["ifc_walls"] > 0 and out["ifc_slabs"] == out["ifc_storeys"] >= 1
        else:
            from fpa.export.ifc_writer import check_ifc_text

            out.update(check_ifc_text(paths["ifc"]))
    return out
