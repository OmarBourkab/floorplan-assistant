"""Optional generative voxel detailing (Sections 3.2.3, 5.5, 6.5; FR-3D-04..06).

A small 3D U-Net fills only the free voxels around the frozen extrusion
(walls, slab, openings) with roof volume. Training data are synthesised
procedurally (no public dataset pairs plans with 3D models): validated plan
extrusions + randomised roof forms (flat with parapet, gable, hip). Loss is
the masked BCE of Equation (12) over the free voxels. Time-boxed (risk R6):
if no checkpoint is configured the plain extrusion is delivered (FR-3D-07).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.net = nn.Sequential(nn.Conv3d(i, o, 3, padding=1), nn.GroupNorm(4, o), nn.SiLU(),
                                 nn.Conv3d(o, o, 3, padding=1), nn.GroupNorm(4, o), nn.SiLU())

    def forward(self, x):
        return self.net(x)


class UNet3D(nn.Module):
    """3 resolution levels, base channels 16-32 (Section 6.5)."""

    def __init__(self, base: int = 16, in_ch: int = 2):
        super().__init__()
        b = base
        self.e1, self.e2, self.e3 = Block(in_ch, b), Block(b, 2 * b), Block(2 * b, 4 * b)
        self.u2, self.d2 = nn.ConvTranspose3d(4 * b, 2 * b, 2, 2), Block(4 * b, 2 * b)
        self.u1, self.d1 = nn.ConvTranspose3d(2 * b, b, 2, 2), Block(2 * b, b)
        self.out = nn.Conv3d(b, 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool3d(e1, 2))
        e3 = self.e3(F.max_pool3d(e2, 2))
        d2 = self.d2(torch.cat([self.u2(e3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.out(d1)[:, 0]


def masked_bce(logits: torch.Tensor, target: torch.Tensor, free: torch.Tensor) -> torch.Tensor:
    """Equation (12): BCE over the non-frozen voxels U only."""
    l = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return (l * free).sum() / free.sum().clamp(min=1)


def plan_to_grid(plan, rules: dict, grid: int = 64) -> tuple[np.ndarray, float, np.ndarray]:
    """Voxelize the extrusion into a grid^3 box (x, y-up, z). Returns the
    frozen occupancy, the pitch and the origin of the grid."""
    from fpa.threed.extrude import extrude

    mesh = extrude(plan, rules, validated=True)
    lo, hi = mesh.bounds
    ext = float(max(hi[0] - lo[0], hi[2] - lo[2], (rules["storey_height_m"] + 3.5)))
    pitch = ext / (grid - 2)
    vg = mesh.voxelized(pitch).fill()
    occ = np.zeros((grid, grid, grid), bool)
    m = vg.matrix
    off = np.round((vg.translation - lo) / pitch).astype(int)
    sl = tuple(slice(max(0, o), min(grid, o + s)) for o, s in zip(off, m.shape))
    occ[sl] = m[tuple(slice(0, s.stop - s.start) for s in sl)]
    return occ, pitch, lo


def synth_roof(occ: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Target occupancy = frozen extrusion + a random roof over the footprint."""
    tgt = occ.copy()
    foot = occ.any(axis=1)  # (x, z)
    ys = np.where(occ.any(axis=(0, 2)))[0]
    if not foot.any() or ys.size == 0:
        return tgt
    top = ys.max() + 1
    xs, zs = np.where(foot)
    x0, x1, z0, z1 = xs.min(), xs.max(), zs.min(), zs.max()
    kind = rng.choice(["flat", "gable", "hip"])
    H = occ.shape[1]
    for x in range(x0, x1 + 1):
        for z in range(z0, z1 + 1):
            if not foot[x, z]:
                continue
            if kind == "flat":
                h = 1 + (2 if (x in (x0, x1) or z in (z0, z1)) else 0)
            elif kind == "gable":
                h = 1 + min(x - x0, x1 - x) // 2
            else:
                h = 1 + min(x - x0, x1 - x, z - z0, z1 - z) // 2
            tgt[x, top:min(H, top + h), z] = True
    return tgt
