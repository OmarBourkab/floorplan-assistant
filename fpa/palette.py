"""Fixed room-type colour palette shared by the data pipeline, the generator
output and the vectorizer (report Sections 3.1.1 and 4.3)."""
from __future__ import annotations

import numpy as np

# index -> (name, RGB). Colours are well separated so that they survive the
# VAE round trip of the diffusion model (report Section 4.5).
CLASSES: list[tuple[str, tuple[int, int, int]]] = [
    ("background", (255, 255, 255)),
    ("living", (230, 159, 0)),
    ("bedroom", (86, 180, 233)),
    ("kitchen", (0, 158, 115)),
    ("bathroom", (204, 121, 167)),
    ("balcony", (240, 228, 66)),
    ("storage", (148, 103, 189)),
    ("circulation", (180, 180, 180)),
    ("wall", (0, 0, 0)),
    ("door", (255, 0, 0)),
    ("window", (0, 60, 160)),
    ("front_door", (120, 0, 0)),
    # appended last so the indices of the classes above do not change;
    # >= 123 RGB units from every other class (smallest existing gap: 63)
    ("stair", (100, 230, 100)),
]
NAMES = [c[0] for c in CLASSES]
IDX = {n: i for i, n in enumerate(NAMES)}
COLORS = np.array([c[1] for c in CLASSES], dtype=np.uint8)
ROOM_IDX = [IDX[n] for n in ("living", "bedroom", "kitchen", "bathroom", "balcony", "storage", "circulation", "stair")]
WALLISH_IDX = [IDX["wall"], IDX["door"], IDX["window"], IDX["front_door"]]


def to_rgb(label: np.ndarray) -> np.ndarray:
    """Label map (H, W) -> RGB image (H, W, 3)."""
    return COLORS[label]


def snap(rgb: np.ndarray) -> np.ndarray:
    """Snap an RGB image (H, W, 3) to the nearest palette class -> label map."""
    flat = rgb.reshape(-1, 3).astype(np.int32)
    d = ((flat[:, None, :] - COLORS[None, :, :].astype(np.int32)) ** 2).sum(-1)
    return d.argmin(1).reshape(rgb.shape[:2]).astype(np.uint8)
