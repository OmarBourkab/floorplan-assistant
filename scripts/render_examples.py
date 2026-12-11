"""Render example outputs (2D vector plan + 3D model) for the report.

    python scripts/render_examples.py --out documentation/examples.png
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from shapely.geometry import LineString, Polygon  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fpa.config import load_config  # noqa: E402
from fpa.generator.procedural import ProceduralGenerator  # noqa: E402
from fpa.loop import run_loop  # noqa: E402
from fpa.palette import COLORS, IDX  # noqa: E402
from fpa.parser.parse import parse  # noqa: E402
from fpa.threed.extrude import extrude  # noqa: E402

BRIEFS = [
    "A single-story 120 m² residence with three bedrooms, two bathrooms, an open-plan kitchen and living area, a balcony and a south-facing entrance.",
    "2 bed flat, 70 m2, one bathroom, separate kitchen, balcony off the living room, entrance from the east",
    "Design a 160 square metre house with four bedrooms, a master bedroom with en-suite bathroom, two bathrooms, storage room and north entrance",
]


def draw_plan(ax, plan, title):
    for r in plan.rooms:
        p = np.array(r.polygon + [r.polygon[0]])
        ax.fill(p[:, 0], -p[:, 1], color=COLORS[IDX[r.type]] / 255, alpha=0.85, lw=0)
        c = Polygon(r.polygon).representative_point()
        ax.text(c.x, -c.y, f"{r.id.replace('_', ' ')}\n{r.area:.1f} m²", ha="center", va="center", fontsize=6.5)
    for w in plan.walls:
        poly = LineString([w.a, w.b]).buffer(w.thickness / 2, cap_style=2)
        x, y = poly.exterior.xy
        ax.fill(x, -np.array(y), color="#111" if w.exterior else ("#333" if w.bearing else "#888"), lw=0)
    for o in plan.openings:
        if o.type == "open":
            continue
        cx, cy = o.center
        h = o.width / 2
        a, b = ((cx - h, cy), (cx + h, cy)) if o.axis == "h" else ((cx, cy - h), (cx, cy + h))
        col = {"door": "white", "front_door": "#7f1d1d", "window": "#2563eb"}[o.type]
        ax.plot([a[0], b[0]], [-a[1], -b[1]], color=col, lw=3.2, solid_capstyle="butt")
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=8.5)


def zbuffer_render(mesh, size=520, azim=35.0, elev=40.0):
    """Small depth-buffered orthographic renderer (matplotlib's 3D painter's
    algorithm mis-orders overlapping faces)."""
    v = mesh.vertices.copy()
    a, e = np.radians(azim), np.radians(elev)
    Ry = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    Rx = np.array([[1, 0, 0], [0, np.cos(e), -np.sin(e)], [0, np.sin(e), np.cos(e)]])
    p = v @ Ry.T @ Rx.T  # x right, y up, z towards viewer
    lo, hi = p[:, :2].min(0), p[:, :2].max(0)
    sc = (size - 20) / (hi - lo).max()
    xy = (p[:, :2] - lo) * sc + 10
    xy[:, 1] = size - xy[:, 1]
    img = np.ones((size, size, 3))
    zb = np.full((size, size), -np.inf)
    light = np.array([0.4, 0.8, 0.45]) / np.linalg.norm([0.4, 0.8, 0.45])
    nrm = mesh.face_normals @ Ry.T @ Rx.T
    cols = mesh.visual.face_colors[:, :3] / 255
    for f, (i, j, k) in enumerate(mesh.faces):
        if nrm[f, 2] <= 0:
            continue  # back face
        A, B, C = xy[i], xy[j], xy[k]
        x0, y0 = np.floor(np.minimum(np.minimum(A, B), C)).astype(int)
        x1, y1 = np.ceil(np.maximum(np.maximum(A, B), C)).astype(int)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, size - 1), min(y1, size - 1)
        if x1 < x0 or y1 < y0:
            continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1) + 0.5, np.arange(y0, y1 + 1) + 0.5)
        d = (B[1] - C[1]) * (A[0] - C[0]) + (C[0] - B[0]) * (A[1] - C[1])
        if abs(d) < 1e-9:
            continue
        w0 = ((B[1] - C[1]) * (gx - C[0]) + (C[0] - B[0]) * (gy - C[1])) / d
        w1 = ((C[1] - A[1]) * (gx - C[0]) + (A[0] - C[0]) * (gy - C[1])) / d
        w2 = 1 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        z = w0 * p[i, 2] + w1 * p[j, 2] + w2 * p[k, 2]
        sub = zb[y0:y1 + 1, x0:x1 + 1]
        upd = inside & (z > sub)
        sub[upd] = z[upd]
        shade = 0.55 + 0.45 * max(0.0, float(nrm[f] @ light))
        img[y0:y1 + 1, x0:x1 + 1][upd] = np.clip(cols[f] * shade, 0, 1)
    return img


def draw_3d(ax, mesh):
    ax.imshow(zbuffer_render(mesh))
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="documentation/examples.png")
    a = ap.parse_args()
    cfg = load_config()
    fig = plt.figure(figsize=(13, 8.4))
    for i, b in enumerate(BRIEFS):
        spec = parse(b)
        r = run_loop(spec, ProceduralGenerator(), cfg, seed=i)
        c = r.validated[0]
        m = c.metrics
        draw_plan(fig.add_subplot(2, 3, i + 1), c.plan,
                  f"{b[:58]}...\nvalidated in cycle {c.cycle} · rooms {m['m_room']:.0%} · adj {m['m_adj']:.0%} · area {m['area_dev']:+.1%}")
        draw_3d(fig.add_subplot(2, 3, i + 4), extrude(c.plan, cfg["rules"]))
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=130)
    print("saved", a.out)


if __name__ == "__main__":
    main()
