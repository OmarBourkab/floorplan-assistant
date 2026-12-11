"""REST API (Table 25): POST /briefs, GET /jobs/{id}, GET /plans/{id},
GET /plans/{id}/export?format=dxf|obj|ifc|glb|png, POST /plans/{id}/edit
(re-check an edited plan; save=true stores it as a new candidate). Serves the
UI at /.

    uvicorn fpa.api.app:app --port 8000
Local, single-user prototype: no authentication (Section 6.7).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from fpa.api.service import Service
from fpa.config import ROOT, load_config
from fpa.schema import VectorPlan


class EditIn(BaseModel):
    floors: list[VectorPlan] = Field(..., min_length=1, max_length=3)
    save: bool = False


class BriefIn(BaseModel):
    brief: str = Field(..., min_length=5, max_length=2000)
    boundary: Optional[list[tuple[float, float]]] = None
    seed: int = 0


def create_app(cfg_path: str | None = None, runs: str | Path | None = None) -> FastAPI:
    cfg = load_config(cfg_path or os.environ.get("FPA_CONFIG"))
    svc = Service(cfg, runs or os.environ.get("FPA_RUNS", ROOT / "runs"))
    app = FastAPI(title="Generative AI Floor Plan Assistant", version="1.0")
    app.state.svc = svc

    @app.post("/briefs")
    def post_brief(b: BriefIn):
        return {"job_id": svc.submit(b.brief, b.boundary, b.seed)}

    @app.get("/jobs/{jid}")
    def get_job(jid: str):
        j = svc.job(jid)
        if j is None:
            raise HTTPException(404, "job not found")
        return j

    @app.get("/plans/{pid}")
    def get_plan(pid: str):
        p = svc.plan(pid)
        if p is None:
            raise HTTPException(404, "plan not found")
        return p

    @app.post("/plans/{pid}/edit")
    def edit(pid: str, e: EditIn):
        out = svc.edit(pid, [json.loads(f.model_dump_json()) for f in e.floors], save=e.save)
        if out is None:
            raise HTTPException(404, "plan not found")
        return out

    @app.get("/plans/{pid}/export")
    def export(pid: str, format: Literal["dxf", "obj", "ifc", "glb", "png"] = "dxf"):
        f = svc.plan_file(pid, format)
        if f is None:
            raise HTTPException(404, "export not available (only validated plans are exported)")
        return FileResponse(f, filename=f"{pid}.{format}")

    @app.get("/health")
    def health():
        return {"ok": True, "generator": cfg["generator"]["backend"], "parser": cfg["parser"]["backend"]}

    app.mount("/ui", StaticFiles(directory=ROOT / "ui", html=True), name="ui")

    @app.get("/")
    def index():
        return RedirectResponse("/ui/")

    return app


app = create_app()
