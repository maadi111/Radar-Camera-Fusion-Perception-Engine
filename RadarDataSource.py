"""
perception/radar/data_source.py
================================
ABSTRACT RadarDataSource interface.

CRITICAL DESIGN NOTE
--------------------
This is the **only file** that changes when swapping to a real radar sensor.

All downstream modules (processor, detector, association, fusion) consume
``RadarDetection`` objects produced by implementations of ``RadarDataSource``.
The interface is intentionally minimal:

    source = ConcreteRadarSource(config)
    detections: list[RadarDetection] = source.get_detections(timestamp)

Any real-radar driver, dataset loader, or hardware SDK wrapper must implement
``get_detections`` and produce ``RadarDetection`` objects.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Core data model
# ---------------------------------------------------------------------------

@dataclass
class RadarDetection:
    """A single FMCW radar detection point.

    Attributes
    ----------
    timestamp        : float  UNIX seconds at detection time
    range            : float  Slant range to target (metres)
    azimuth          : float  Azimuth angle (degrees, positive = left of boresight)
    elevation        : float  Elevation angle (degrees) — 0 for 2-D radar
    radial_velocity  : float  Doppler radial velocity (m/s, negative = approaching)
    snr              : float  Signal-to-noise ratio (dB)
    rcs              : float  Radar cross-section estimate (dBsm), -inf if unknown
    detection_id     : int    Index within this frame's detection list
    """

    timestamp: float
    range: float                          # metres
    azimuth: float                        # degrees
    elevation: float = 0.0               # degrees
    radial_velocity: float = 0.0         # m/s
    snr: float = 0.0                     # dB
    rcs: float = float("-inf")           # dBsm
    detection_id: int = -1

    # ------------------------------------------------------------------
    # Derived quantities
    # ------------------------------------------------------------------

    def to_cartesian_radar_frame(self) -> Tuple[float, float, float]:
        """Convert polar detection to Cartesian radar frame.

        Radar frame convention:
            X_r = forward (range along boresight)
            Y_r = left
            Z_r = up

        Returns
        -------
        (x, y, z) in metres, in the radar sensor frame.
        """
        az_rad = math.radians(self.azimuth)
        el_rad = math.radians(self.elevation)

        x = self.range * math.cos(el_rad) * math.cos(az_rad)
        y = self.range * math.cos(el_rad) * math.sin(az_rad)
        z = self.range * math.sin(el_rad)
        return (x, y, z)

    def to_cartesian_world_xz(self) -> Tuple[float, float]:
        """Return (X_world, Z_world) — forward/lateral bird's-eye-view.

        This is the 2-D projection used for BEV visualisation.
        X_world = forward, Z_world = lateral (right).
        """
        az_rad = math.radians(self.azimuth)
        x = self.range * math.cos(az_rad)
        z = self.range * math.sin(az_rad)
        return (x, z)

    def to_numpy(self) -> np.ndarray:
        """Return [range, azimuth_rad, radial_velocity] as numpy array."""
        return np.array(
            [self.range, math.radians(self.azimuth), self.radial_velocity],
            dtype=np.float64,
        )

    def position_2d(self) -> np.ndarray:
        """Return [x, y] position in radar Cartesian frame (metres)."""
        x, y, _ = self.to_cartesian_radar_frame()
        return np.array([x, y], dtype=np.float64)


# ---------------------------------------------------------------------------
# Abstract interface
# ---------------------------------------------------------------------------

class RadarDataSource(ABC):
    """Abstract base class for all radar data sources.

    Concrete implementations:
        SyntheticRadarSource   — synthetic FMCW detections for demo/tests
        NuScenesRadarSource    — nuScenes dataset loader (loader.py)
        TiMmwaveSource         — TI mmWave hardware driver (user-provided)
    """

    @abstractmethod
    def get_detections(self, timestamp: float) -> List[RadarDetection]:
        """Return all radar detections for the current measurement epoch.

        Parameters
        ----------
        timestamp : float  Current UNIX timestamp (seconds).

        Returns
        -------
        List of ``RadarDetection`` objects.  May be empty if no detections.
        """
        ...

    @abstractmethod
    def reset(self) -> None:
        """Reset internal state (e.g. for replaying a dataset)."""
        ...

    @property
    @abstractmethod
    def update_rate_hz(self) -> float:
        """Nominal update rate of this data source in Hz."""
        ...

    def get_detections_since(
        self,
        last_timestamp: float,
        current_timestamp: float,
    ) -> List[RadarDetection]:
        """Helper: get detections between two timestamps.

        Default implementation just calls get_detections(current_timestamp).
        Dataset loaders may override to return buffered detections.
        """
        return self.get_detections(current_timestamp)
