"""
coordinates/camera_frame.py
============================
Camera coordinate frame utilities.

Camera frame convention (OpenCV / standard):
    X_c = right
    Y_c = down
    Z_c = forward (optical axis)

Origin at the camera optical centre.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class CameraPoint:
    """A point in the camera coordinate frame (metres)."""
    x: float   # right
    y: float   # down
    z: float   # forward (depth)

    def to_numpy(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float64)

    @classmethod
    def from_numpy(cls, arr: np.ndarray) -> "CameraPoint":
        return cls(x=float(arr[0]), y=float(arr[1]), z=float(arr[2]))

    def project_to_pixel(self, fx: float, fy: float, cx: float, cy: float) -> Tuple[float, float]:
        """Project to image plane pixel (u, v)."""
        if self.z <= 0:
            return (-1.0, -1.0)
        u = fx * self.x / self.z + cx
        v = fy * self.y / self.z + cy
        return (float(u), float(v))

    @property
    def depth(self) -> float:
        """Depth (Z distance) in metres."""
        return self.z
