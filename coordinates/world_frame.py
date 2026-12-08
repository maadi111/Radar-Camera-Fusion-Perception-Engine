"""
coordinates/world_frame.py
===========================
World (vehicle body) coordinate frame utilities.

World frame convention:
    X_w = forward (vehicle heading)
    Y_w = left
    Z_w = up

The ego vehicle is at the origin.  All object positions are expressed
relative to the ego at the time of measurement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np


@dataclass
class WorldPoint:
    """A 3-D point in the world / vehicle frame (metres)."""
    x: float   # forward
    y: float   # left
    z: float   # up

    def to_numpy(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float64)

    @classmethod
    def from_numpy(cls, arr: np.ndarray) -> "WorldPoint":
        return cls(x=float(arr[0]), y=float(arr[1]), z=float(arr[2]))

    def distance_to(self, other: "WorldPoint") -> float:
        """Euclidean 3-D distance."""
        return math.sqrt(
            (self.x - other.x) ** 2
            + (self.y - other.y) ** 2
            + (self.z - other.z) ** 2
        )

    def distance_2d(self, other: "WorldPoint") -> float:
        """2-D ground-plane distance."""
        return math.sqrt(
            (self.x - other.x) ** 2
            + (self.y - other.y) ** 2
        )

    def to_bev(self) -> Tuple[float, float]:
        """Bird's-eye-view (X_forward, Y_left)."""
        return (self.x, self.y)


@dataclass
class Trajectory:
    """Sequence of world positions over time."""
    points: List[WorldPoint] = field(default_factory=list)
    timestamps: List[float] = field(default_factory=list)

    def append(self, point: WorldPoint, timestamp: float) -> None:
        self.points.append(point)
        self.timestamps.append(timestamp)

    def __len__(self) -> int:
        return len(self.points)

    @property
    def latest(self) -> WorldPoint:
        return self.points[-1]

    def as_numpy(self) -> np.ndarray:
        """Return (N, 3) array of positions."""
        return np.array([p.to_numpy() for p in self.points], dtype=np.float64)
