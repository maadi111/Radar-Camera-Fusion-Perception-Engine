"""
perception/radar/synthetic.py
==============================
SyntheticRadarSource — implements RadarDataSource.

Generates realistic FMCW radar detections around simulated moving vehicles.
Each vehicle follows a constant-velocity trajectory in the radar's 2-D FOV.
Gaussian noise is added to range, azimuth, and radial velocity based on
the radar noise model in configs/radar.yaml.

This is the *route B* placeholder — no real hardware or dataset required.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from perception.radar.data_source import RadarDataSource, RadarDetection


@dataclass
class _SimVehicle:
    """Internal state of a simulated vehicle in radar frame."""
    vehicle_id: int
    x: float         # forward (m)
    y: float         # lateral (m)
    vx: float        # forward velocity (m/s)
    vy: float        # lateral velocity (m/s)
    rcs_dbsm: float  # radar cross-section


class SyntheticRadarSource(RadarDataSource):
    """Generates synthetic FMCW radar point detections.

    Simulates N vehicles approaching the ego vehicle.
    Each call to ``get_detections`` advances the simulation by dt seconds
    and returns noisy polar-domain detections.

    Parameters
    ----------
    config : dict  Parsed radar.yaml (or equivalent dict)
    """

    def __init__(self, config: dict) -> None:
        self._config = config
        fov = config.get("field_of_view", {})
        noise = config.get("noise", {})
        synth = config.get("synthetic", {})

        self._az_min: float = float(fov.get("azimuth_min_deg", -60.0))
        self._az_max: float = float(fov.get("azimuth_max_deg", 60.0))
        self._range_min: float = float(fov.get("range_min_m", 0.5))
        self._range_max: float = float(fov.get("range_max_m", 100.0))
        self._vel_min: float = float(fov.get("velocity_min_mps", -30.0))
        self._vel_max: float = float(fov.get("velocity_max_mps", 30.0))

        self._range_std: float = float(noise.get("range_std_m", 0.15))
        self._az_std: float = float(noise.get("azimuth_std_deg", 1.0))
        self._vel_std: float = float(noise.get("velocity_std_mps", 0.10))
        self._snr_mean: float = float(noise.get("snr_mean_db", 18.0))
        self._snr_std: float = float(noise.get("snr_std_db", 4.0))

        self._update_rate: float = float(synth.get("update_rate_hz", 20.0))
        num_vehicles: int = int(synth.get("num_vehicles", 3))
        seed: int = int(synth.get("seed", 42))

        self._rng = random.Random(seed)
        np.random.seed(seed)

        self._vehicles: List[_SimVehicle] = self._init_vehicles(num_vehicles)
        self._last_timestamp: Optional[float] = None
        self._dt: float = 1.0 / self._update_rate

    # ------------------------------------------------------------------
    @property
    def update_rate_hz(self) -> float:
        return self._update_rate

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Reset simulation to initial state."""
        num = len(self._vehicles)
        self._vehicles = self._init_vehicles(num)
        self._last_timestamp = None

    # ------------------------------------------------------------------
    def _init_vehicles(self, n: int) -> List[_SimVehicle]:
        vehicles = []
        for i in range(n):
            az = self._rng.uniform(self._az_min * 0.6, self._az_max * 0.6)
            r = self._rng.uniform(20.0, 70.0)
            az_rad = math.radians(az)
            x0 = r * math.cos(az_rad)
            y0 = r * math.sin(az_rad)
            # Vehicles approaching (negative vx) with slight lateral drift
            vx = self._rng.uniform(-12.0, -4.0)
            vy = self._rng.uniform(-1.0, 1.0)
            rcs = self._rng.uniform(5.0, 20.0)
            vehicles.append(
                _SimVehicle(
                    vehicle_id=i,
                    x=x0,
                    y=y0,
                    vx=vx,
                    vy=vy,
                    rcs_dbsm=rcs,
                )
            )
        return vehicles

    # ------------------------------------------------------------------
    def _advance(self, dt: float) -> None:
        """Advance simulation by dt seconds."""
        for v in self._vehicles:
            v.x += v.vx * dt
            v.y += v.vy * dt
            # Wrap-around: if vehicle too close or behind, reset to far field
            r = math.hypot(v.x, v.y)
            if r < self._range_min or v.x < 0.5:
                az = self._rng.uniform(self._az_min * 0.6, self._az_max * 0.6)
                r_new = self._rng.uniform(60.0, 80.0)
                az_rad = math.radians(az)
                v.x = r_new * math.cos(az_rad)
                v.y = r_new * math.sin(az_rad)

    # ------------------------------------------------------------------
    def get_detections(self, timestamp: float) -> List[RadarDetection]:
        """Advance simulation and return noisy radar detections."""
        if self._last_timestamp is None:
            dt = self._dt
        else:
            dt = timestamp - self._last_timestamp
            dt = max(0.001, min(dt, 1.0))  # clamp to [1ms, 1s]
        self._last_timestamp = timestamp

        self._advance(dt)

        detections: List[RadarDetection] = []
        for idx, v in enumerate(self._vehicles):
            r_true = math.hypot(v.x, v.y)
            az_true = math.degrees(math.atan2(v.y, v.x))

            # True radial velocity = dot(velocity, range_unit_vector)
            ux = v.x / (r_true + 1e-9)
            uy = v.y / (r_true + 1e-9)
            rv_true = v.vx * ux + v.vy * uy   # negative = approaching

            # Out of FOV check
            if not (self._range_min <= r_true <= self._range_max):
                continue
            if not (self._az_min <= az_true <= self._az_max):
                continue

            # Add measurement noise
            r_meas = float(r_true + np.random.normal(0.0, self._range_std))
            az_meas = float(az_true + np.random.normal(0.0, self._az_std))
            rv_meas = float(rv_true + np.random.normal(0.0, self._vel_std))
            snr = float(
                self._snr_mean
                - 40.0 * math.log10(r_true / 10.0 + 0.1)  # range-dependent SNR
                + np.random.normal(0.0, self._snr_std)
            )
            snr = max(0.0, snr)

            detections.append(
                RadarDetection(
                    timestamp=timestamp,
                    range=max(self._range_min, r_meas),
                    azimuth=float(np.clip(az_meas, self._az_min, self._az_max)),
                    radial_velocity=float(np.clip(rv_meas, self._vel_min, self._vel_max)),
                    snr=snr,
                    rcs=v.rcs_dbsm,
                    detection_id=idx,
                )
            )

        return detections

    # ------------------------------------------------------------------
    def get_ground_truth_positions(self) -> List[tuple]:
        """Return [(x, y, vx, vy)] for evaluation purposes."""
        return [(v.x, v.y, v.vx, v.vy) for v in self._vehicles]
