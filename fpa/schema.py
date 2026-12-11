"""Shared data contracts (interfaces F1-F6 of the report, Table 10).

Every module exchanges data through these Pydantic models, so a change of a
field breaks the contract tests instead of failing silently downstream.
"""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator

SCHEMA_VERSION = "1.1"  # 1.1: storeys 1-3, stair rooms, RoomReq.floor, Violation.floor

# Reduced taxonomy: 7 functional classes (report Section 4.5, "about eight")
# plus the stair, which links the storeys of a multi-storey home.
ROOM_TYPES = ("living", "bedroom", "kitchen", "bathroom", "balcony", "storage", "circulation", "stair")
MAX_STOREYS = 3
RoomType = Literal["living", "bedroom", "kitchen", "bathroom", "balcony", "storage", "circulation", "stair"]
HABITABLE = ("living", "bedroom")
Orientation = Literal["N", "E", "S", "W"]


class RoomReq(BaseModel):
    """One required room of the specification."""

    id: str = Field(..., description="Unique id, e.g. 'bedroom_1'")
    type: RoomType
    target_area: float = Field(..., gt=0, description="Target area in m^2")
    floor: int = Field(0, ge=0, lt=MAX_STOREYS, description="Storey index, 0 = ground floor")


class Spec(BaseModel):
    """Structured specification s = (T, n, A_s, E_s, o) of Equation (1)."""

    schema_version: str = SCHEMA_VERSION
    rooms: list[RoomReq]
    adjacency: list[tuple[str, str]] = Field(default_factory=list)
    total_area: float = Field(..., gt=10, lt=1000, description="Requested floor area in m^2")
    entrance: Orientation = "S"
    boundary: Optional[list[tuple[float, float]]] = Field(
        default=None, description="Site boundary polygon in metres (x right, y down = south)")
    storeys: int = Field(1, ge=1, le=MAX_STOREYS, description="Number of storeys (1-3)")

    @model_validator(mode="after")
    def check_refs(self) -> "Spec":
        ids = [r.id for r in self.rooms]
        if len(ids) != len(set(ids)):
            raise ValueError("room ids must be unique")
        if not self.rooms:
            raise ValueError("at least one room is required")
        known = set(ids)
        for a, b in self.adjacency:
            if a not in known or b not in known:
                raise ValueError(f"adjacency references unknown room: {a}-{b}")
            if a == b:
                raise ValueError("self-adjacency is not allowed")
        if self.boundary is not None and len(self.boundary) < 3:
            raise ValueError("boundary needs at least 3 vertices")
        floors = {r.floor for r in self.rooms}
        if max(floors) >= self.storeys:
            raise ValueError(f"room on floor {max(floors)} but the home has {self.storeys} storey(s)")
        if self.storeys > 1:
            for k in range(self.storeys):
                if k not in floors:
                    raise ValueError(f"floor {k} has no rooms")
                n_st = sum(1 for r in self.rooms if r.floor == k and r.type == "stair")
                if n_st != 1:
                    raise ValueError(f"floor {k} needs exactly one stair (has {n_st})")
            for a, b in self.adjacency:
                if self.room(a).floor != self.room(b).floor:
                    raise ValueError(f"adjacency {a}-{b} links two different floors")
        return self

    # convenience -----------------------------------------------------------
    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for r in self.rooms:
            out[r.type] = out.get(r.type, 0) + 1
        return out

    def built_area(self) -> float:
        """Indoor area of all floors (balconies are built outside the structural footprint)."""
        return float(sum(r.target_area for r in self.rooms if r.type != "balcony"))

    def floor_built_area(self) -> float:
        """Indoor area of the largest floor: sizes the common footprint."""
        per = [sum(r.target_area for r in self.rooms if r.type != "balcony" and r.floor == k)
               for k in range(self.storeys)]
        return float(max(per))

    def floor_spec(self, k: int) -> "Spec":
        """Single-storey spec of floor k (the generator works floor by floor)."""
        rooms = [r.model_copy(update={"floor": 0}) for r in self.rooms if r.floor == k]
        ids = {r.id for r in rooms}
        return Spec(rooms=rooms, adjacency=[(a, b) for a, b in self.adjacency if a in ids and b in ids],
                    total_area=round(max(sum(r.target_area for r in rooms), 10.01), 2),
                    entrance=self.entrance, boundary=self.boundary, storeys=1)

    def room(self, rid: str) -> RoomReq:
        return next(r for r in self.rooms if r.id == rid)


class Violation(BaseModel):
    """One entry of the violation report (flow F4)."""

    rule: Literal["span", "room_area", "room_width", "load_path", "egress", "vectorization", "vertical"]
    floor: Optional[int] = None  # storey index for multi-storey homes
    room: Optional[str] = None
    room_type: Optional[str] = None
    measured: Optional[float] = None
    limit: Optional[float] = None
    location: Optional[tuple[float, float]] = None
    message: str = ""

    @property
    def severity(self) -> int:
        """Weights of Equation (7)."""
        return {"load_path": 3, "egress": 3, "vectorization": 3, "vertical": 3, "span": 2}.get(self.rule, 1)


class ValidationReport(BaseModel):
    schema_version: str = SCHEMA_VERSION
    valid: bool
    violations: list[Violation] = Field(default_factory=list)
    metrics: dict = Field(default_factory=dict)

    @property
    def weighted_count(self) -> int:
        return sum(v.severity for v in self.violations)


class VRoom(BaseModel):
    id: str
    type: str
    polygon: list[tuple[float, float]]  # cell polygon in metres (to wall centre lines)
    area: float  # clear area in m^2 (cell minus half wall thickness)


class VWall(BaseModel):
    a: tuple[float, float]
    b: tuple[float, float]
    exterior: bool
    bearing: bool
    thickness: float


class VOpening(BaseModel):
    type: Literal["door", "window", "front_door", "open"]
    center: tuple[float, float]
    width: float
    axis: Literal["h", "v"]  # orientation of the host wall
    rooms: list[str] = Field(default_factory=list)


class VectorPlan(BaseModel):
    """Vector plan P = Phi(x) of Equation (3); all coordinates in metres."""

    schema_version: str = SCHEMA_VERSION
    footprint: list[tuple[float, float]]
    rooms: list[VRoom]
    walls: list[VWall]
    openings: list[VOpening]
    entrance_room: Optional[str] = None

    def total_area(self) -> float:
        return float(sum(r.area for r in self.rooms))
