"""
perception/radar/detector.py
=============================
CFAR-style radar detection wrapper.

Wraps the ``RadarDataSource`` interface (or FMCWProcessor output) and
post-processes raw detections into structured ``RadarDetection`` objects
with quality filtering.

In the synthetic pipeline this is lightweight — detections are already in
the right format. In a real hardware pipeline this would apply:
  - SNR threshold filtering
  - Stationary clutter removal (zero-Doppler filter)
  - Ground-clutter suppression
  - Cluster merging (DBSCAN)
"""

from __future__ import annotations

import logging
from typing import List, Optional

import numpy as np

from perception.radar.data_source import RadarDataSource, RadarDetection

logger = logging.getLogger(__name__)


class RadarCFARDetector:
    """Post-processes raw radar detections with quality gates.

    Parameters
    ----------
    config : dict   Parsed radar.yaml
    source : RadarDataSource   Underlying data source
    """

    def __init__(self, config: dict, source: RadarDataSource) -> None:
        self._config = config
        self._source = source
        cfar = config.get("cfar", {})
        fov = config.get("field_of_view", {})

        self._snr_threshold_db: float = float(cfar.get("threshold_offset_db", 6.0))
        self._min_range: float = float(fov.get("range_min_m", 0.5))
        self._max_range: float = float(fov.get("range_max_m", 100.0))
        self._az_min: float = float(fov.get("azimuth_min_deg", -60.0))
        self._az_max: float = float(fov.get("azimuth_max_deg", 60.0))
        self._remove_stationary: bool = True
        self._stationary_vel_thresh: float = 0.3  # m/s

    # ------------------------------------------------------------------
    def detect(self, timestamp: float) -> List[RadarDetection]:
        """Fetch raw detections from source and apply quality filters.

        Returns
        -------
        Filtered list of RadarDetection objects.
        """
        raw = self._source.get_detections(timestamp)
        return self._filter(raw)

    # ------------------------------------------------------------------
    def _filter(self, detections: List[RadarDetection]) -> List[RadarDetection]:
        """Apply SNR, range, azimuth, and motion filters."""
        filtered: List[RadarDetection] = []
        for d in detections:
            # Range gate
            if not (self._min_range <= d.range <= self._max_range):
                continue
            # Azimuth gate
            if not (self._az_min <= d.azimuth <= self._az_max):
                continue
            # SNR threshold
            if d.snr < self._snr_threshold_db:
                continue
            # Optional stationary clutter filter
            if self._remove_stationary:
                if abs(d.radial_velocity) < self._stationary_vel_thresh:
                    continue
            filtered.append(d)

        logger.debug(
            "RadarCFARDetector: %d raw → %d filtered detections",
            len(detections),
            len(filtered),
        )
        return filtered
