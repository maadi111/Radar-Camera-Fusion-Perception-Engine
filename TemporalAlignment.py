"""
synchronization/temporal_alignment.py
=======================================
Timestamp-based alignment of camera detections and radar measurements.

Strategy
--------
1. **Nearest-neighbour sync**: For each camera frame timestamp t_c, find
   the radar measurement list whose timestamp is closest to t_c.
   O(n log n) via binary search on a sorted radar timestamp buffer.

2. **Motion-model predict-to-timestamp** (optional): Compensate for
   residual time offset Δt by propagating radar Cartesian positions
   forward in time using radial velocity.

Usage
-----
aligner = TemporalAligner(max_dt=0.1)
synced = aligner.align(camera_dets, radar_dets)
# synced.camera_detections  — camera detections at t_c
# synced.radar_detections   — nearest radar detections (possibly propagated)
# synced.dt                 — actual time difference
"""

from __future__ import annotations

import bisect
import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

from perception.camera.detector import Detection
from perception.radar.data_source import RadarDetection

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Synchronized measurement bundle
# ---------------------------------------------------------------------------

@dataclass
class SynchronizedMeasurement:
    """A time-aligned bundle of camera and radar measurements.

    Attributes
    ----------
    timestamp         : float  Reference timestamp (camera)
    camera_detections : list   Camera Detection objects
    radar_detections  : list   Radar RadarDetection objects
    dt                : float  Time difference camera - radar (seconds)
    is_interpolated   : bool   True if radar was motion-propagated
    """

    timestamp: float
    camera_detections: List[Detection]
    radar_detections: List[RadarDetection]
    dt: float = 0.0
    is_interpolated: bool = False


# ---------------------------------------------------------------------------
# Pure function: single nearest-timestamp match
# ---------------------------------------------------------------------------

def nearest_timestamp_match(
    query_ts: float,
    candidate_ts: List[float],
) -> Tuple[int, float]:
    """Find the index of the nearest timestamp in a sorted list.

    Parameters
    ----------
    query_ts      : float  timestamp to query
    candidate_ts  : list   sorted list of candidate timestamps

    Returns
    -------
    (index, delta_t)  where delta_t = candidate_ts[index] - query_ts
    """
    if not candidate_ts:
        return (-1, float("inf"))

    idx = bisect.bisect_left(candidate_ts, query_ts)

    if idx == 0:
        return (0, candidate_ts[0] - query_ts)
    if idx >= len(candidate_ts):
        return (len(candidate_ts) - 1, candidate_ts[-1] - query_ts)

    # Check both neighbors
    before = idx - 1
    after = idx
    dt_before = abs(candidate_ts[before] - query_ts)
    dt_after = abs(candidate_ts[after] - query_ts)

    if dt_before <= dt_after:
        return (before, candidate_ts[before] - query_ts)
    else:
        return (after, candidate_ts[after] - query_ts)


# ---------------------------------------------------------------------------
# TemporalAligner class
# ---------------------------------------------------------------------------

class TemporalAligner:
    """Aligns camera and radar measurement streams by timestamp.

    Maintains a rolling buffer of radar measurements indexed by timestamp.
    For each call to ``align()``, finds the radar sweep closest to the
    camera timestamp.

    Parameters
    ----------
    max_dt         : float  Maximum allowed time difference (seconds).
                            Pairs with |Δt| > max_dt are rejected.
    propagate      : bool   If True, motion-model propagate radar points
                            to the camera timestamp.
    buffer_size    : int    Maximum number of radar sweeps to buffer.
    """

    def __init__(
        self,
        max_dt: float = 0.1,
        propagate: bool = True,
        buffer_size: int = 50,
    ) -> None:
        self._max_dt = max_dt
        self._propagate = propagate
        self._buffer_size = buffer_size

        # Buffer: sorted list of timestamps → list of RadarDetection
        self._radar_buffer: List[Tuple[float, List[RadarDetection]]] = []

    # ------------------------------------------------------------------
    def add_radar_sweep(
        self,
        timestamp: float,
        detections: List[RadarDetection],
    ) -> None:
        """Add a new radar sweep to the internal buffer."""
        # Insert in sorted order by timestamp
        ts_list = [t for t, _ in self._radar_buffer]
        idx = bisect.bisect_right(ts_list, timestamp)
        self._radar_buffer.insert(idx, (timestamp, detections))

        # Trim old entries
        if len(self._radar_buffer) > self._buffer_size:
            self._radar_buffer = self._radar_buffer[-self._buffer_size:]

    # ------------------------------------------------------------------
    def align(
        self,
        camera_detections: List[Detection],
        camera_timestamp: float,
        radar_detections: Optional[List[RadarDetection]] = None,
        radar_timestamp: Optional[float] = None,
    ) -> SynchronizedMeasurement:
        """Align camera detections with nearest radar sweep.

        Parameters
        ----------
        camera_detections : list  Camera Detection objects
        camera_timestamp  : float Camera frame timestamp
        radar_detections  : list  (optional) Radar sweep to add before alignment
        radar_timestamp   : float (optional) Timestamp for the new radar sweep

        Returns
        -------
        SynchronizedMeasurement
        """
        # Add new radar sweep if provided
        if radar_detections is not None:
            ts = radar_timestamp if radar_timestamp is not None else camera_timestamp
            self.add_radar_sweep(ts, radar_detections)

        if not self._radar_buffer:
            logger.debug("No radar data in buffer; returning camera-only measurement.")
            return SynchronizedMeasurement(
                timestamp=camera_timestamp,
                camera_detections=camera_detections,
                radar_detections=[],
                dt=float("inf"),
            )

        # Find nearest radar sweep
        ts_list = [t for t, _ in self._radar_buffer]
        nearest_idx, dt = nearest_timestamp_match(camera_timestamp, ts_list)
        radar_ts, nearest_radar = self._radar_buffer[nearest_idx]

        if abs(dt) > self._max_dt:
            logger.warning(
                "Temporal mismatch too large: |Δt|=%.4f s > max=%.4f s",
                abs(dt),
                self._max_dt,
            )
            return SynchronizedMeasurement(
                timestamp=camera_timestamp,
                camera_detections=camera_detections,
                radar_detections=[],
                dt=float(dt),
            )

        # Optional motion-model propagation
        propagated = nearest_radar
        is_interp = False
        if self._propagate and abs(dt) > 1e-4:
            propagated = self._propagate_radar(nearest_radar, float(-dt))
            is_interp = True

        return SynchronizedMeasurement(
            timestamp=camera_timestamp,
            camera_detections=camera_detections,
            radar_detections=propagated,
            dt=float(dt),
            is_interpolated=is_interp,
        )

    # ------------------------------------------------------------------
    def _propagate_radar(
        self,
        detections: List[RadarDetection],
        dt: float,
    ) -> List[RadarDetection]:
        """Propagate radar detections forward in time by dt seconds.

        Uses radial velocity to update range:
            r(t + dt) ≈ r(t) + v_r * dt

        This is a first-order approximation valid for small |dt|.
        """
        propagated: List[RadarDetection] = []
        for d in detections:
            new_range = d.range + d.radial_velocity * dt
            new_range = max(0.01, new_range)
            propagated.append(
                RadarDetection(
                    timestamp=d.timestamp + dt,
                    range=new_range,
                    azimuth=d.azimuth,
                    elevation=d.elevation,
                    radial_velocity=d.radial_velocity,
                    snr=d.snr,
                    rcs=d.rcs,
                    detection_id=d.detection_id,
                )
            )
        return propagated

    # ------------------------------------------------------------------
    def clear_buffer(self) -> None:
        """Clear the radar buffer."""
        self._radar_buffer.clear()
