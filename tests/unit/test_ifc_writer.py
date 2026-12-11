"""Pure-Python IFC writer: valid IFC4, and the export path works when the
compiled IfcOpenShell library is blocked (Windows Application Control)."""
import pytest

from fpa.export import exporters
from fpa.export.ifc_writer import check_ifc_text, ifc_guid, write_ifc


def test_guid_is_22_chars():
    import uuid

    g = ifc_guid(uuid.UUID(int=2**128 - 1))
    assert len(g) == 22 and g[0] in "0123"


def test_text_checker(two_room_plan, cfg, tmp_path):
    p = write_ifc(two_room_plan, tmp_path / "a.ifc", cfg["rules"], flip=exporters._f)
    chk = check_ifc_text(p)
    assert chk["ifc_ok"] and chk["ifc_walls"] == 5 and chk["ifc_spaces"] == 2 and chk["ifc_slabs"] == 1


def test_output_passes_ifcopenshell_validation(two_room_plan, cfg, tmp_path):
    if not exporters.ifcopenshell_available():
        pytest.skip("IfcOpenShell cannot be loaded here (missing or blocked); the text checker covers this case")
    import ifcopenshell
    import ifcopenshell.validate

    p = write_ifc(two_room_plan, tmp_path / "a.ifc", cfg["rules"], flip=exporters._f)
    f = ifcopenshell.open(str(p))
    assert len(f.by_type("IfcWall")) == 5 and len(f.by_type("IfcSpace")) == 2 and len(f.by_type("IfcSlab")) == 1
    logger = ifcopenshell.validate.json_logger()
    ifcopenshell.validate.validate(f, logger)
    assert not logger.statements, logger.statements[:3]
    import ifcopenshell.geom

    s = ifcopenshell.geom.settings()
    shape = ifcopenshell.geom.create_shape(s, f.by_type("IfcWall")[0])
    assert len(shape.geometry.verts) > 0


def test_export_falls_back_when_ifcopenshell_is_blocked(two_room_plan, cfg, tmp_path, monkeypatch):
    monkeypatch.setattr(exporters, "ifcopenshell_available", lambda: False)
    p = exporters.export_ifc(two_room_plan, tmp_path / "b.ifc", cfg["rules"])
    chk = exporters.check_exports({"ifc": p})
    assert chk["ifc_ok"] and chk["ifc_checker"] == "text"
