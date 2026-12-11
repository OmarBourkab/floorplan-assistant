"""Job runner + storage (Section 6.7): one job at a time on the GPU, every
intermediate result stored under runs/<job_id>/<rank>/, metadata in SQLite.

A "plan" row is one candidate home: one storey, or 2-3 stacked storeys
(floors.json holds every storey; vector.json / raster.png are the ground
floor, kept for single-storey clients). Edited plans from the UI are stored as
new candidates of the same job (Service.edit)."""
from __future__ import annotations

import json
import queue
import sqlite3
import threading
import time
import traceback
import uuid
from pathlib import Path

import cv2

from fpa.building import run_building, validate_floors
from fpa.config import config_hash, load_config
from fpa.export.exporters import check_exports, export_dxf, export_ifc, export_mesh
from fpa.geometry.vectorize import rasterize_vector
from fpa.palette import to_rgb
from fpa.parser.parse import parse
from fpa.preprocessing.rasterize import Canvas
from fpa.schema import Spec, VectorPlan
from fpa.threed.extrude import extrude_building


def make_generator(cfg: dict):
    if cfg["generator"]["backend"] == "diffusion":
        from fpa.generator.diffusion import DiffusionGenerator

        return DiffusionGenerator(cfg)
    from fpa.generator.procedural import ProceduralGenerator

    return ProceduralGenerator()


class Service:
    def __init__(self, cfg: dict | None = None, root: str | Path = "runs"):
        self.cfg = cfg or load_config()
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db_path = self.root / "fpa.sqlite"
        with self._db() as db:
            db.execute("create table if not exists jobs(id text primary key, brief text, status text, created real, "
                       "spec text, result text, error text, log text)")
            db.execute("create table if not exists plans(id text primary key, job_id text, rank int, validated int, "
                       "metrics text, dir text)")
        self.q: queue.Queue = queue.Queue()
        self._gen = None
        threading.Thread(target=self._worker, daemon=True).start()

    def _db(self):
        return sqlite3.connect(self.db_path, timeout=30)

    @property
    def generator(self):
        if self._gen is None:
            self._gen = make_generator(self.cfg)
        return self._gen

    # ---------------------------------------------------------------- API ---
    def submit(self, brief: str, boundary=None, seed: int = 0) -> str:
        jid = uuid.uuid4().hex[:12]
        with self._db() as db:
            db.execute("insert into jobs values(?,?,?,?,?,?,?,?)", (jid, brief, "queued", time.time(), None, None, None, "[]"))
        self.q.put((jid, brief, boundary, seed))
        return jid

    def job(self, jid: str) -> dict | None:
        with self._db() as db:
            row = db.execute("select id, brief, status, created, spec, result, error, log from jobs where id=?", (jid,)).fetchone()
            if not row:
                return None
            plans = db.execute("select id, rank, validated, metrics from plans where job_id=? order by rank", (jid,)).fetchall()
        return {"id": row[0], "brief": row[1], "status": row[2], "created": row[3],
                "spec": json.loads(row[4]) if row[4] else None, "result": json.loads(row[5]) if row[5] else None,
                "error": row[6], "log": json.loads(row[7] or "[]"),
                "plans": [{"id": p[0], "rank": p[1], "validated": bool(p[2]), "metrics": json.loads(p[3])} for p in plans]}

    def plan(self, pid: str) -> dict | None:
        with self._db() as db:
            row = db.execute("select dir, validated from plans where id=?", (pid,)).fetchone()
        if not row:
            return None
        d = Path(row[0])
        plan = json.loads((d / "vector.json").read_text(encoding="utf-8")) if (d / "vector.json").exists() else None
        report = json.loads((d / "report.json").read_text(encoding="utf-8"))
        metrics = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        if (d / "floors.json").exists():
            floors = json.loads((d / "floors.json").read_text(encoding="utf-8"))
        else:  # runs stored before multi-storey support
            floors = [{"level": 0, "plan": plan, "report": report, "metrics": metrics}]
        return {"id": pid, "validated": bool(row[1]), "plan": plan, "report": report, "metrics": metrics,
                "floors": floors, "storeys": len(floors),
                "edited": (d / "edited.json").exists(),
                "exports": sorted(p.suffix[1:] for p in d.iterdir() if p.stem == "plan")}

    def plan_file(self, pid: str, fmt: str) -> Path | None:
        with self._db() as db:
            row = db.execute("select dir from plans where id=?", (pid,)).fetchone()
        if not row:
            return None
        p = Path(row[0]) / ("raster.png" if fmt == "png" else f"plan.{fmt}")
        return p if p.exists() else None

    # ------------------------------------------------------------- worker ---
    def _log(self, jid: str, msg: str, status: str | None = None):
        with self._db() as db:
            log = json.loads(db.execute("select log from jobs where id=?", (jid,)).fetchone()[0] or "[]")
            log.append(f"{time.strftime('%H:%M:%S')} {msg}")
            db.execute("update jobs set log=?" + (", status=?" if status else "") + " where id=?",
                       (json.dumps(log), status, jid) if status else (json.dumps(log), jid))

    def _worker(self):
        while True:
            jid, brief, boundary, seed = self.q.get()
            try:
                self.run_job(jid, brief, boundary, seed)
            except Exception as e:  # never kill the worker
                with self._db() as db:
                    db.execute("update jobs set status='failed', error=? where id=?", (f"{e}\n{traceback.format_exc()[-1500:]}", jid))

    def run_job(self, jid: str, brief: str, boundary=None, seed: int = 0):
        cfg = self.cfg
        t0 = time.time()
        self._log(jid, "parsing brief", "parsing")
        spec = parse(brief, boundary=boundary, backend=cfg["parser"]["backend"], cfg=cfg, max_retries=cfg["parser"]["max_retries"])
        with self._db() as db:
            db.execute("update jobs set spec=? where id=?", (spec.model_dump_json(), jid))
        floors = f", {spec.storeys} storeys" if spec.storeys > 1 else ""
        self._log(jid, f"spec: {spec.counts()} {spec.total_area} m2{floors}, entrance {spec.entrance}", "generating")
        res = run_building(spec, self.generator, cfg, seed=seed, log=lambda m: self._log(jid, m))
        jdir = self.root / jid
        jdir.mkdir(exist_ok=True)
        meta = {"run_id": jid, "config_hash": config_hash(cfg)}
        for rank, b in enumerate(res.candidates):
            self._store(jid, rank, [c.label for c in b.floors], b.plans, [c.report for c in b.floors],
                        [c.metrics for c in b.floors], b.report, {**b.metrics, "cycle": b.floors[-1].cycle,
                                                                   "seed": b.floors[0].seed}, b.valid, meta)
        result = {"validated": res.ok, "cycles_used": res.cycles_used, "n_sampled": res.n_sampled, "storeys": spec.storeys,
                  "history": res.history, "timings": {**res.timings, "job_s": round(time.time() - t0, 3)}, **meta}
        (jdir / "manifest.json").write_text(json.dumps({"brief": brief, "spec": json.loads(spec.model_dump_json()), **result}, indent=1), encoding="utf-8")
        with self._db() as db:
            db.execute("update jobs set result=?, status=? where id=?", (json.dumps(result), "done" if res.ok else "not_validated", jid))
        self._log(jid, f"finished in {time.time() - t0:.1f}s, {'validated' if res.ok else 'NOT validated'}")

    def _store(self, jid: str, rank: int, labels, plans, reports, metrics, report, merged_metrics, valid: bool,
               meta: dict, edited: dict | None = None) -> str:
        """Write one candidate home (all storeys) and, if validated, its 3D
        model and exports (only validated plans are exported, S2.7)."""
        cfg = self.cfg
        pid = f"{jid}-{rank}"
        d = self.root / jid / str(rank)
        d.mkdir(parents=True, exist_ok=True)
        for k, lab in enumerate(labels):
            name = "raster.png" if k == 0 else f"raster_{k}.png"
            cv2.imwrite(str(d / name), cv2.cvtColor(to_rgb(lab), cv2.COLOR_RGB2BGR))
        (d / "report.json").write_text(report.model_dump_json(indent=1), encoding="utf-8")
        (d / "metrics.json").write_text(json.dumps(merged_metrics), encoding="utf-8")
        if plans and plans[0] is not None:
            (d / "vector.json").write_text(plans[0].model_dump_json(), encoding="utf-8")
        floors = [{"level": k, "plan": json.loads(p.model_dump_json()) if p is not None else None,
                   "report": json.loads(r.model_dump_json()), "metrics": m}
                  for k, (p, r, m) in enumerate(zip(plans, reports, metrics))]
        (d / "floors.json").write_text(json.dumps(floors), encoding="utf-8")
        if edited is not None:
            (d / "edited.json").write_text(json.dumps(edited), encoding="utf-8")
        if valid and all(p is not None for p in plans):
            self._log(jid, f"3D + export of candidate {rank}" + (" (edited)" if edited else ""))
            ps = list(plans)
            mesh = extrude_building(ps, cfg["rules"], validated=True)
            writers = {"obj": lambda: export_mesh(mesh, d / "plan.obj"), "glb": lambda: export_mesh(mesh, d / "plan.glb"),
                       "dxf": lambda: export_dxf(ps if len(ps) > 1 else ps[0], d / "plan.dxf", meta),
                       "ifc": lambda: export_ifc(ps if len(ps) > 1 else ps[0], d / "plan.ifc", cfg["rules"], meta)}
            paths = {}
            for fmt, write in writers.items():  # one failing format must not fail the job
                try:
                    paths[fmt] = write()
                except Exception as e:
                    self._log(jid, f"{fmt.upper()} export failed: {type(e).__name__}: {str(e)[:160]}")
            try:
                chk = check_exports({k: v for k, v in paths.items() if k != "glb"})
            except Exception as e:
                chk = {"error": f"{type(e).__name__}: {str(e)[:160]}"}
            (d / "export_check.json").write_text(json.dumps(chk), encoding="utf-8")
        with self._db() as db:
            db.execute("insert or replace into plans values(?,?,?,?,?,?)",
                       (pid, jid, rank, int(valid), json.dumps(merged_metrics), str(d)))
        return pid

    # -------------------------------------------------------------- edits ---
    def edit(self, pid: str, floors: list[dict], save: bool = False) -> dict | None:
        """Re-check an edited candidate (UI editing). Every storey goes
        through the rule engine again (bearing walls and clear areas are
        recomputed, upper floors re-stacked). save=True stores it as a new
        candidate of the job, with 3D and exports when it passes."""
        with self._db() as db:
            row = db.execute("select job_id from plans where id=?", (pid,)).fetchone()
            if not row:
                return None
            jrow = db.execute("select spec from jobs where id=?", (row[0],)).fetchone()
        jid = row[0]
        spec = Spec.model_validate_json(jrow[0]) if jrow and jrow[0] else None
        plans = [VectorPlan.model_validate(f) for f in floors]
        res = validate_floors(plans, spec, self.cfg)
        out = {"validated": res["report"].valid, "report": json.loads(res["report"].model_dump_json()),
               "metrics": res["metrics_merged"],
               "floors": [{"level": k, "plan": json.loads(p.model_dump_json()), "report": json.loads(r.model_dump_json()),
                           "metrics": m} for k, (p, r, m) in enumerate(zip(res["plans"], res["reports"], res["metrics"]))]}
        if save:
            with self._db() as db:
                rank = 1 + (db.execute("select max(rank) from plans where job_id=?", (jid,)).fetchone()[0] or 0)
            canvas = Canvas(self.cfg["raster"]["size"], self.cfg["raster"]["px_per_m"])
            labels = [rasterize_vector(p, canvas) for p in res["plans"]]
            meta = {"run_id": jid, "config_hash": config_hash(self.cfg)}
            out["id"] = self._store(jid, rank, labels, res["plans"], res["reports"], res["metrics"], res["report"],
                                    {**res["metrics_merged"], "cycle": "edit", "seed": None}, res["report"].valid, meta,
                                    edited={"from": pid, "time": time.time()})
        return out
