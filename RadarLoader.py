"""
perception/radar/loader.py
===========================
Dataset loader stub for *route A* — loading radar data from public
automotive datasets (nuScenes, Oxford Radar RobotCar, OIF format).

This file provides:
  - NuScenesRadarSource  — placeholder implementing RadarDataSource
  - OIFRadarLoader       — placeholder for Oxford Innovative Futures format

To activate a real loader:
1. Install the dataset SDK (e.g. ``pip install nuscenes-devkit``).
2. Fill in the ``__init__`` and ``get_detections`` methods below.
3. Set ``source: nuscenes`` in configs/radar.yaml.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from perception.radar.data_source import RadarDataSource, RadarDetection

logger = logging.getLogger(__name__)


class NuScenesRadarSource(RadarDataSource):
    """Load radar detections from the nuScenes dataset.

    nuScenes provides 5-spoke FMCW radar (Continental ARS430) at ~13 Hz.
    Each radar sweep provides: x, y (ego-frame), vx, vy, dyn_prop, rcs.

    Parameters
    ----------
    config : dict   Parsed radar.yaml
    """

    def __init__(self, config: dict) -> None:
        self._config = config
        self._data_root: str = config.get("data_root", "./data/nuscenes")
        self._version: str = config.get("version", "v1.0-mini")
        self._nusc = None          # nuscenes.NuScenes instance
        self._sample_tokens: list = []
        self._cursor: int = 0
        self._rate: float = 13.0   # Hz

        logger.warning(
            "NuScenesRadarSource: dataset loading not yet implemented. "
            "Install nuscenes-devkit and implement get_detections()."
        )

    @property
    def update_rate_hz(self) -> float:
        return self._rate

    def reset(self) -> None:
        self._cursor = 0

    def get_detections(self, timestamp: float) -> List[RadarDetection]:
        """TODO: Load from nuScenes radar sweep at `timestamp`.

        Implementation outline:
        1. self._nusc = NuScenes(version=self._version, dataroot=self._data_root)
        2. Find nearest sample token by timestamp.
        3. Load radar point cloud from sample['data']['RADAR_FRONT'].
        4. Convert (x, y, vx, vy) to (range, azimuth, radial_velocity).
        5. Return list of RadarDetection objects.
        """
        logger.debug("NuScenesRadarSource.get_detections called (stub).")
        return []


class OIFRadarLoader(RadarDataSource):
    """Placeholder for Oxford Innovative Futures (OIF) radar format.

    OIF stores radar data as range-azimuth-Doppler point clouds in CSV/HDF5.
    """

    def __init__(self, config: dict) -> None:
        self._config = config
        self._rate: float = 4.0    # OIF Navtech CTS350-X: 4 Hz

    @property
    def update_rate_hz(self) -> float:
        return self._rate

    def reset(self) -> None:
        pass

    def get_detections(self, timestamp: float) -> List[RadarDetection]:
        """TODO: Implement OIF HDF5/CSV loader."""
        return []
