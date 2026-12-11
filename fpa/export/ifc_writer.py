"""Pure-Python IFC4 writer (ISO 10303-21 / ISO 16739-1:2018).

Fallback for machines where the compiled IfcOpenShell library cannot be
loaded (for example when Windows Application Control blocks its DLL). Writes
the same entity set as the IfcOpenShell exporter: project with SI units,
site, building, one storey per floor (elevation k x floor-to-floor height),
walls and slabs as extruded solids (the slab of an upper floor has an opening
over the stair below), stairs (IfcStair, one solid per step) and spaces.
The output is verified against IfcOpenShell's schema validator in
tests/unit/test_ifc_writer.py.
"""
from __future__ import annotations

import math
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

_ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$"


def ifc_guid(u: uuid.UUID) -> str:
    """128-bit UUID -> 22-character IFC GlobalId."""
    n = u.int
    chars = []
    for _ in range(22):
        chars.append(_ALPHABET[n & 63])
        n >>= 6
    return "".join(reversed(chars))


def _s(text: str) -> str:
    """STEP string literal (ASCII; quotes doubled)."""
    text = text.encode("ascii", "replace").decode("ascii").replace("\\", "\\\\").replace("'", "''")
    return f"'{text}'"


def _f(x: float) -> str:
    v = f"{float(x):.6f}"
    return "0." if v in ("0.000000", "-0.000000") else v.rstrip("0")


class _Writer:
    def __init__(self, seed: str):
        self.lines: list[str] = []
        self.n = 0
        self.seed = seed

    def add(self, entity: str) -> str:
        self.n += 1
        self.lines.append(f"#{self.n}={entity};")
        return f"#{self.n}"

    def guid(self) -> str:
        return _s(ifc_guid(uuid.uuid5(uuid.NAMESPACE_URL, f"{self.seed}/{self.n}")))

    def point(self, *xyz) -> str:
        return self.add(f"IFCCARTESIANPOINT(({','.join(_f(v) for v in xyz)}))")

    def direction(self, *xyz) -> str:
        return self.add(f"IFCDIRECTION(({','.join(_f(v) for v in xyz)}))")

    def placement3d(self, x=0.0, y=0.0, z=0.0, angle=0.0) -> str:
        return self.add(f"IFCAXIS2PLACEMENT3D({self.point(x, y, z)},{self.direction(0, 0, 1)},"
                        f"{self.direction(math.cos(angle), math.sin(angle), 0)})")

    def local(self, rel: str | None, **kw) -> str:
        return self.add(f"IFCLOCALPLACEMENT({rel or '$'},{self.placement3d(**kw)})")

    def extrusion(self, profile: str, depth: float, body: str) -> str:
        solid = self.add(f"IFCEXTRUDEDAREASOLID({profile},{self.placement3d()},{self.direction(0, 0, 1)},{_f(depth)})")
        rep = self.add(f"IFCSHAPEREPRESENTATION({body},'Body','SweptSolid',({solid}))")
        return self.add(f"IFCPRODUCTDEFINITIONSHAPE($,$,({rep}))")

    def polyline(self, pts) -> str:
        ids = [self.add(f"IFCCARTESIANPOINT(({_f(x)},{_f(y)}))") for x, y in pts]
        return self.add(f"IFCPOLYLINE(({','.join(ids + ids[:1])}))")

    def polygon_profile(self, pts, holes=()) -> str:
        outer = self.polyline(pts)
        if holes:
            inner = [self.polyline(h) for h in holes]
            return self.add(f"IFCARBITRARYPROFILEDEFWITHVOIDS(.AREA.,$,{outer},({','.join(inner)}))")
        return self.add(f"IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,{outer})")

    def boxes_shape(self, boxes, body: str) -> str:
        """One extruded rectangle per (cx, cy, dx, dy, height) box, one representation."""
        items = []
        for cx, cy, dx, dy, h in boxes:
            pos2d = self.add(f"IFCAXIS2PLACEMENT2D({self.add(f'IFCCARTESIANPOINT(({_f(cx)},{_f(cy)}))')},$)")
            prof = self.add(f"IFCRECTANGLEPROFILEDEF(.AREA.,$,{pos2d},{_f(dx)},{_f(dy)})")
            items.append(self.add(f"IFCEXTRUDEDAREASOLID({prof},{self.placement3d()},{self.direction(0, 0, 1)},{_f(h)})"))
        rep = self.add(f"IFCSHAPEREPRESENTATION({body},'Body','SweptSolid',({','.join(items)}))")
        return self.add(f"IFCPRODUCTDEFINITIONSHAPE($,$,({rep}))")


STOREY_NAMES = ["Ground floor", "First floor", "Second floor"]
SLAB = 0.2


def _stair_room(plan):
    st = [r for r in plan.rooms if r.type == "stair"]
    if not st:
        return None
    from shapely.geometry import Polygon

    return max(st, key=lambda r: Polygon(r.polygon).area)


def write_ifc(plan, path: str | Path, rules: dict, meta: dict | None = None, flip=lambda p: (float(p[0]), float(-p[1]))) -> Path:
    """VectorPlan, or a list of them (one per storey, ground floor first) ->
    IFC4 file. `flip` maps plan coordinates (y south) to IFC (y north)."""
    from shapely.geometry import Polygon

    from fpa.threed.extrude import _hall_point, stair_boxes

    floors = plan if isinstance(plan, (list, tuple)) else [plan]
    meta = meta or {}
    H = rules["storey_height_m"]
    name = meta.get("run_id", "Floor plan assistant")
    w = _Writer(seed=f"fpa/{name}")
    units = [w.add("IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.)"), w.add("IFCSIUNIT(*,.AREAUNIT.,$,.SQUARE_METRE.)"),
             w.add("IFCSIUNIT(*,.VOLUMEUNIT.,$,.CUBIC_METRE.)"), w.add("IFCSIUNIT(*,.PLANEANGLEUNIT.,$,.RADIAN.)")]
    ua = w.add(f"IFCUNITASSIGNMENT(({','.join(units)}))")
    ctx = w.add(f"IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-05,{w.placement3d()},$)")
    body = w.add(f"IFCGEOMETRICREPRESENTATIONSUBCONTEXT('Body','Model',*,*,*,*,{ctx},$,.MODEL_VIEW.,$)")
    project = w.add(f"IFCPROJECT({w.guid()},$,{_s(name)},$,$,$,$,({ctx}),{ua})")
    site_pl = w.local(None)
    site = w.add(f"IFCSITE({w.guid()},$,'Site',$,$,{site_pl},$,$,.ELEMENT.,$,$,$,$,$)")
    bld_pl = w.local(site_pl)
    building = w.add(f"IFCBUILDING({w.guid()},$,'Building',$,$,{bld_pl},$,$,.ELEMENT.,$,$,$)")
    w.add(f"IFCRELAGGREGATES({w.guid()},$,$,$,{project},({site}))")
    w.add(f"IFCRELAGGREGATES({w.guid()},$,$,$,{site},({building}))")
    storeys = []
    for k, fl in enumerate(floors):
        z = k * (H + SLAB)
        st_pl = w.local(bld_pl, z=z)
        label = STOREY_NAMES[k] if k < len(STOREY_NAMES) else f"Floor {k}"
        storey = w.add(f"IFCBUILDINGSTOREY({w.guid()},$,{_s(label)},$,$,{st_pl},$,$,.ELEMENT.,{_f(z)})")
        storeys.append(storey)
        elements, spaces = [], []
        for i, wl in enumerate(fl.walls):
            (x0, y0), (x1, y1) = flip(wl.a), flip(wl.b)
            L = math.hypot(x1 - x0, y1 - y0)
            if L < 0.05:
                continue
            pl = w.local(st_pl, x=x0, y=y0, angle=math.atan2(y1 - y0, x1 - x0))
            centre = w.add("IFCCARTESIANPOINT((" + _f(L / 2) + ",0.))")
            pos2d = w.add("IFCAXIS2PLACEMENT2D(" + centre + ",$)")
            prof = w.add("IFCRECTANGLEPROFILEDEF(.AREA.,$," + pos2d + "," + _f(L) + "," + _f(wl.thickness) + ")")
            shape = w.extrusion(prof, H, body)
            kind = "EXT" if wl.exterior else ("BRG" if wl.bearing else "PRT")
            elements.append(w.add(f"IFCWALL({w.guid()},$,'{kind}-{k}-{i}',$,$,{pl},{shape},$,.NOTDEFINED.)"))
        # slab; upper floors have an opening over the stair of the floor below
        holes = []
        below = _stair_room(floors[k - 1]) if k > 0 else None
        if below is not None:
            hole = Polygon(below.polygon).buffer(-0.05, join_style=2)
            if not hole.is_empty:
                holes.append([flip(p) for p in list(hole.exterior.coords)[:-1]])
        pl = w.local(st_pl, z=-SLAB)
        shape = w.extrusion(w.polygon_profile([flip(p) for p in fl.footprint], holes), SLAB, body)
        elements.append(w.add(f"IFCSLAB({w.guid()},$,{_s(('Ground slab' if k == 0 else label + ' slab'))},$,$,{pl},{shape},$,.FLOOR.)"))
        # stair from this floor to the next
        sr = _stair_room(fl)
        if sr is not None and k < len(floors) - 1:
            kind, boxes = stair_boxes(Polygon(sr.polygon), H + SLAB, toward=_hall_point(fl, sr.id))
            bx = []
            for a0, a1, b0, b1, top in boxes:
                (fx0, fy0), (fx1, fy1) = flip((a0, b0)), flip((a1, b1))
                bx.append(((fx0 + fx1) / 2, (fy0 + fy1) / 2, abs(fx1 - fx0), abs(fy1 - fy0), top))
            shape = w.boxes_shape(bx, body)
            ptype = ".STRAIGHT_RUN_STAIR." if kind == "straight" else ".HALF_TURN_STAIR."
            elements.append(w.add(f"IFCSTAIR({w.guid()},$,{_s(f'Stair {k}-{k + 1}')},$,$,{w.local(st_pl)},{shape},$,{ptype})"))
        for r in fl.rooms:
            pl = w.local(st_pl)
            shape = w.extrusion(w.polygon_profile([flip(p) for p in r.polygon]), H, body)
            spaces.append(w.add(f"IFCSPACE({w.guid()},$,{_s(r.id)},$,$,{pl},{shape},{_s(f'{r.type} {r.area:.1f} m2')},.ELEMENT.,.INTERNAL.,$)"))
        w.add(f"IFCRELCONTAINEDINSPATIALSTRUCTURE({w.guid()},$,$,$,({','.join(elements)}),{storey})")
        if spaces:
            w.add(f"IFCRELAGGREGATES({w.guid()},$,$,$,{storey},({','.join(spaces)}))")
    w.add(f"IFCRELAGGREGATES({w.guid()},$,$,$,{building},({','.join(storeys)}))")

    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    path = Path(path)
    header = ["ISO-10303-21;", "HEADER;", "FILE_DESCRIPTION(('ViewDefinition [DesignTransferView]'),'2;1');",
              f"FILE_NAME({_s(path.name)},'{stamp}',(''),(''),'floorplan-assistant','floorplan-assistant','');",
              "FILE_SCHEMA(('IFC4'));", "ENDSEC;", "DATA;"]
    path.write_text("\n".join(header + w.lines + ["ENDSEC;", "END-ISO-10303-21;", ""]), encoding="ascii", newline="\n")
    return path


def check_ifc_text(path: str | Path) -> dict:
    """Structural check without IfcOpenShell: header/footer, unique ids, every
    #reference defined, entity counts."""
    text = Path(path).read_text(encoding="ascii", errors="replace")
    defs = re.findall(r"^#(\d+)=([A-Z0-9]+)\(", text, flags=re.M)
    ids = [int(i) for i, _ in defs]
    data = text.split("DATA;", 1)[-1]
    refs = {int(r) for r in re.findall(r"#(\d+)", re.sub(r"^#\d+=", "", data, flags=re.M))}
    kinds = [k for _, k in defs]
    ok = (text.startswith("ISO-10303-21;") and "FILE_SCHEMA(('IFC4'))" in text and text.rstrip().endswith("END-ISO-10303-21;")
          and len(ids) == len(set(ids)) and refs <= set(ids))
    n_storeys = kinds.count("IFCBUILDINGSTOREY")
    return {"ifc_walls": kinds.count("IFCWALL"), "ifc_spaces": kinds.count("IFCSPACE"), "ifc_slabs": kinds.count("IFCSLAB"),
            "ifc_storeys": n_storeys, "ifc_stairs": kinds.count("IFCSTAIR"),
            "ifc_ok": bool(ok and kinds.count("IFCWALL") > 0 and n_storeys >= 1 and kinds.count("IFCSLAB") == n_storeys),
            "ifc_checker": "text"}
