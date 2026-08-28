"""
coordinates/radar_frame.py
===========================
Radar coordinate frame utilities.

Radar frame convention (automotive):
    X_r = forward (boresight)
    Y_r = left
    Z_r = up

Polar coordinates:
    range   r     : slant distance (metres)
    azimuth az    : angle from boresight, positive left (degrees)
    elevation el  : angle from horizontal, positive up (degrees)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class RadarPoint:
    """A point in the radar coordinate frame (Cartesian, metres)."""
    x: float   # forward
    y: float   # left
    z: float   # up

    def to_numpy(self) -> np.ndarray:
        return np.array([self.x, self.y, self.z], dtype=np.float64)

    @classmethod
    def from_polar(cls, r: float, az_deg: float, el_deg: float = 0.0) -> "RadarPoint":
        """Construct from polar (range, azimuth, elevation)."""
        az = math.radians(az_deg)
        el = math.radians(el_deg)
        x = r * math.cos(el) * math.cos(az)
        y = r * math.cos(el) * math.sin(az)
        z = r * math.sin(el)
        return cls(x=x, y=y, z=z)

    def to_polar(self) -> Tuple[float, float, float]:
        """Convert to (range, azimuth_deg, elevation_deg)."""
        r = math.sqrt(self.x ** 2 + self.y ** 2 + self.z ** 2)
        az = math.degrees(math.atan2(self.y, self.x))
        el = math.degrees(math.asin(self.z / (r + 1e-12)))
        return (r, az, el)

    def range_2d(self) -> float:
        """2-D ground range."""
        return math.sqrt(self.x ** 2 + self.y ** 2)
