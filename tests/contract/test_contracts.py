"""Integration / contract tests T1-T7 (report Table 35)."""
import time

import numpy as np
import pytest

from fpa.export.exporters import check_exports, export_dxf, export_ifc, export_mesh
from fpa.generator.conditioning import Conditioning, layout_prior, render_condition
from fpa.generator.procedural import ProceduralGenerator
from fpa.geometry.rules import validate
from fpa.geometry.vectorize import VecParams, VectorizationError, vectorize
from fpa.loop import apply_directives, run_loop
from fpa.palette import IDX
from fpa.parser.parse import parse
from fpa.schema import ValidationReport, Violation
from fpa.threed.extrude import NotValidatedError, extrude


def test_T1_parser_to_generator(canvas, cfg):
    spec = parse("3 bedroom house, 120 m2, two bathrooms, south entrance")
    b = spec.boundary or [(-6, -5), (6, -5), (6, 5), (-6, 5)]
    img = render_condition(Conditioning(spec=spec, boundary=b, seeds=layout_prior(spec, b)), canvas)
    assert img.dtype == np.uint8


def test_T2_vectorization_failure_is_a_violation(canvas, cfg):
    empty = np.zeros((canvas.size, canvas.size), np.uint8)
    with pytest.raises(VectorizationError):
        vectorize(empty, canvas, VecParams.from_cfg(cfg))


def test_T3_each_directive_changes_conditioning(cfg):
    spec = parse("2 bedroom flat, 70 m2, one bathroom, east entrance")
    b = [(-5, -4), (5, -4), (5, 4), (-5, 4)]
    cond = Conditioning(spec=spec, boundary=b, seeds=layout_prior(spec, b))
    rng = np.random.default_rng(0)
    cases = [Violation(rule="room_area", room_type="bedroom", measured=4.0, limit=6.5),
             Violation(rule="room_width", room_type="bedroom", measured=1.8, limit=2.1),
             Violation(rule="span", measured=7.0, limit=5.0),
             Violation(rule="load_path"), Violation(rule="egress", room_type="bathroom"), Violation(rule="vectorization")]
    for v in cases:
        new = apply_directives(cond, ValidationReport(valid=False, violations=[v]), cfg["rules"], rng)
        assert new.history, v.rule
        assert new.model_dump() if hasattr(new, "model_dump") else True


def test_T3_loop_terminates_within_K(cfg):
    class Broken:
        def sample(self, cond, canvas, n, seeds):
            return [np.zeros((canvas.size, canvas.size), np.uint8) for _ in range(n)]

    r = run_loop(parse("2 bedroom flat 60 m2"), Broken(), cfg)
    assert not r.ok and r.cycles_used == cfg["loop"]["max_cycles"]
    assert r.n_sampled == cfg["loop"]["n_candidates"] * (cfg["loop"]["max_cycles"] + 1)


def test_T4_only_validated_plans_reach_3d(two_room_plan, cfg):
    with pytest.raises(NotValidatedError):
        extrude(two_room_plan, cfg["rules"], validated=False)


@pytest.fixture(scope="module")
def validated(cfg):
    r = run_loop(parse("A single-story 120 m² residence with three bedrooms, two bathrooms, an open-plan kitchen and living area, a balcony and a south-facing entrance."),
                 ProceduralGenerator(), cfg, seed=1)
    assert r.ok
    assert all(validate(c.plan, cfg["rules"]).valid for c in r.validated)
    return r.validated[0].plan


def test_T5_exports_are_valid(validated, cfg, tmp_path):
    m = extrude(validated, cfg["rules"])
    p = {"dxf": export_dxf(validated, tmp_path / "p.dxf"), "obj": export_mesh(m, tmp_path / "p.obj"),
         "ifc": export_ifc(validated, tmp_path / "p.ifc", cfg["rules"])}
    chk = check_exports(p)
    assert chk["dxf_errors"] == 0 and chk["obj_ok"] and chk["ifc_ok"]
    assert chk["ifc_spaces"] == len(validated.rooms)


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    from fastapi.testclient import TestClient

    from fpa.api.app import create_app

    return TestClient(create_app(runs=tmp_path_factory.mktemp("runs")))


def _wait(client, jid, timeout=60):
    t = time.time()
    while time.time() - t < timeout:
        j = client.get(f"/jobs/{jid}").json()
        if j["status"] in ("done", "not_validated", "failed"):
            return j
        time.sleep(0.3)
    raise TimeoutError


def test_T6_api_endpoints(client):
    jid = client.post("/briefs", json={"brief": "2 bed flat, 70 m2, one bathroom, open-plan kitchen, entrance from the east"}).json()["job_id"]
    j = _wait(client, jid)
    assert j["status"] == "done" and j["plans"]
    pid = j["plans"][0]["id"]
    p = client.get(f"/plans/{pid}").json()
    assert p["validated"] and p["report"]["valid"] and p["plan"]["rooms"]
    for fmt in ("dxf", "obj", "ifc", "glb", "png"):
        r = client.get(f"/plans/{pid}/export", params={"format": fmt})
        assert r.status_code == 200 and len(r.content) > 100, fmt
    assert client.get("/ui/").status_code == 200
    assert client.get("/jobs/nope").status_code == 404


def test_T7_end_to_end_latency(client):
    briefs = ["A 95 m2 home with 2 bedrooms, 2 bathrooms, kitchen open to the living room, a pantry, east-facing entrance.",
              "Four-bedroom bungalow, 150 m2, two baths, utility room, terrace next to the living room, west entrance.",
              "Small 55 sqm apartment: one bedroom, 1 bath, open kitchen with living room. Entry on the west side."]
    for b in briefs:
        j = _wait(client, client.post("/briefs", json={"brief": b}).json()["job_id"])
        assert j["status"] in ("done", "not_validated")
        assert j["result"]["timings"]["job_s"] < 30
