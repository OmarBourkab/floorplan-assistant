"""Vector geometry (metres) <-> palette-coded raster (report Section 4.5).

Coordinate convention everywhere: x to the east, y to the south (image rows),
origin at the centre of the canvas. Nearest-neighbour filling only, so colours
are never blended.
"""
from __future__ import annotations

import cv2
import numpy as np
from shapely.geometry import MultiPolygon, Polygon

from fpa.palette import IDX, to_rgb  # noqa: F401  (IDX used by callers)


class Canvas:
    def __init__(self, size: int = 512, px_per_m: float = 20.0):
        self.size = size
        self.ppm = px_per_m

    def to_px(self, xy: np.ndarray) -> np.ndarray:
        return np.asarray(xy, dtype=np.float64) * self.ppm + self.size / 2.0

    def to_m(self, px: np.ndarray) -> np.ndarray:
        return (np.asarray(px, dtype=np.float64) - self.size / 2.0) / self.ppm

    def fill(self, label: np.ndarray, geom, cls: int) -> None:
        polys = [geom] if isinstance(geom, Polygon) else list(getattr(geom, "geoms", []))
        for p in polys:
            if not isinstance(p, Polygon) or p.is_empty:
                continue
            ext = np.round(self.to_px(np.asarray(p.exterior.coords)[:, :2])).astype(np.int32)
            if not p.interiors:
                cv2.fillPoly(label, [ext], int(cls))
                continue
            # a hole keeps what is underneath (e.g. the room enclosed by a
            # closed ring of wall), it is not cleared to background
            m = np.zeros(label.shape[:2], np.uint8)
            cv2.fillPoly(m, [ext], 1)
            for hole in p.interiors:
                h = np.round(self.to_px(np.asarray(hole.coords)[:, :2])).astype(np.int32)
                cv2.fillPoly(m, [h], 0)
            label[m.astype(bool)] = cls


def render_plan(plan: dict, canvas: Canvas) -> np.ndarray:
    """Metric plan dict (from resplan.convert) -> label map (uint8)."""
    lab = np.zeros((canvas.size, canvas.size), np.uint8)
    canvas.fill(lab, plan["footprint"], IDX["circulation"])
    order = ["circulation", "storage", "balcony", "bathroom", "kitchen", "bedroom", "living", "stair"]
    for t in order:
        for rt, p in plan["rooms"]:
            if rt == t:
                canvas.fill(lab, p, IDX[t])
    canvas.fill(lab, plan["wall"], IDX["wall"])
    canvas.fill(lab, plan["window"], IDX["window"])
    canvas.fill(lab, plan["door"], IDX["door"])
    # upper-floor mode (dataset augmentation): no entrance on this level, the
    # front door opening is drawn as solid wall
    canvas.fill(lab, plan["front_door"], IDX["wall"] if plan.get("upper") else IDX["front_door"])
    return lab


def render_rgb(plan: dict, canvas: Canvas) -> np.ndarray:
    return to_rgb(render_plan(plan, canvas))


def boundary_mask(footprint: Polygon, canvas: Canvas) -> np.ndarray:
    m = np.zeros((canvas.size, canvas.size), np.uint8)
    canvas.fill(m, footprint, 1)
    return m
