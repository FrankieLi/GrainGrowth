"""Read IceNine .mic layers.

A .mic file is one 2D layer of a near-field HEDM reconstruction.
Line 1: side length L (mm) of the generation-0 triangle.
Each further line is one equilateral triangle ("voxel" in IceNine terms):
  x y z updown generation phase phi1 Phi phi2 confidence
(x, y) is the left-most vertex. updown = 1 (UP, apex above) or 2 (DOWN).
The triangle side is L / 2**generation. Euler angles are Bunge, degrees.
Geometry follows libXDM/MicIO.cpp.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SQRT3 = np.sqrt(3.0)


@dataclass
class MicLayer:
    side0: float          # generation-0 side length (mm)
    xy: np.ndarray        # (n, 2) left-most vertex
    up: np.ndarray        # (n,) bool, True for UP triangles
    gen: np.ndarray       # (n,) int
    phase: np.ndarray     # (n,) int
    euler: np.ndarray     # (n, 3) Bunge, degrees
    conf: np.ndarray      # (n,) float

    @property
    def side(self) -> np.ndarray:
        return self.side0 / 2.0 ** self.gen

    def vertices(self) -> np.ndarray:
        """(n, 3, 2) triangle vertices."""
        s = self.side
        h = s * SQRT3 / 2.0
        sign = np.where(self.up, 1.0, -1.0)
        v0 = self.xy
        v1 = self.xy + np.stack([s, np.zeros_like(s)], 1)
        v2 = self.xy + np.stack([s / 2.0, sign * h], 1)
        return np.stack([v0, v1, v2], 1)

    def centroids(self) -> np.ndarray:
        return self.vertices().mean(1)


def read_mic(path: str | Path) -> MicLayer:
    path = Path(path)
    with open(path) as f:
        side0 = float(f.readline().split()[0])
    a = np.loadtxt(path, skiprows=1, ndmin=2)
    if a.shape[1] < 10:
        raise ValueError(f"{path}: expected 10 columns, got {a.shape[1]}")
    return MicLayer(
        side0=side0,
        xy=a[:, 0:2].copy(),
        up=a[:, 3].astype(int) == 1,
        gen=a[:, 4].astype(int),
        phase=a[:, 5].astype(int),
        euler=a[:, 6:9].copy(),
        conf=a[:, 9].copy(),
    )


def layer_files(folder: str | Path, pattern: str = r"_z(\d+)\.mic$") -> list[tuple[int, Path]]:
    """Return [(layer index, path)] sorted by index, for files like *_z12.mic."""
    rx = re.compile(pattern)
    out = []
    for p in Path(folder).iterdir():
        m = rx.search(p.name)
        if m:
            out.append((int(m.group(1)), p))
    return sorted(out)
