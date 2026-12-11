import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fpa.config import load_config  # noqa: E402
from fpa.preprocessing.rasterize import Canvas  # noqa: E402
from fpa.schema import VectorPlan, VOpening, VRoom, VWall  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def canvas(cfg):
    return Canvas(cfg["raster"]["size"], cfg["raster"]["px_per_m"])


def rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


@pytest.fixture
def two_room_plan():
    """Hand-built 8 x 4 m plan: bedroom | living, door between, front door
    into the living room. Valid under the default rules."""
    return VectorPlan(
        footprint=rect(0, 0, 8, 4),
        rooms=[VRoom(id="bedroom_1", type="bedroom", polygon=rect(0, 0, 4, 4), area=14.1),
               VRoom(id="living_1", type="living", polygon=rect(4, 0, 8, 4), area=14.1)],
        walls=[VWall(a=(0, 0), b=(8, 0), exterior=True, bearing=True, thickness=0.25),
               VWall(a=(8, 0), b=(8, 4), exterior=True, bearing=True, thickness=0.25),
               VWall(a=(8, 4), b=(0, 4), exterior=True, bearing=True, thickness=0.25),
               VWall(a=(0, 4), b=(0, 0), exterior=True, bearing=True, thickness=0.25),
               VWall(a=(4, 0), b=(4, 4), exterior=False, bearing=True, thickness=0.2)],
        openings=[VOpening(type="door", center=(4, 2), width=0.9, axis="v", rooms=["bedroom_1", "living_1"]),
                  VOpening(type="front_door", center=(6, 4), width=1.0, axis="h", rooms=["living_1"])],
        entrance_room="living_1",
    )
