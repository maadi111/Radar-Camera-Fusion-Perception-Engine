"""
perception/radar/astyx.py
==========================
Loader for the Astyx HiRes2019 radar-camera dataset
(https://github.com/under-the-radar/radar_dataset_astyx).

Layout expected under ``root``::

    calibration/NNNNNN.json     K + 4x4 T_to_ref_COS for every sensor
    camera_front/NNNNNN.jpg
    radar_6455/NNNNNN.txt       header + rows of  X Y Z V_r Mag
    groundtruth_obj3d/NNNNNN.json

The reference frame is the radar frame: X forward, Y left, Z up.

Two things worth knowing, both measured on the data:

* Frames carry **no timestamps** and consecutive frames are not a continuous
  drive (median nearest-car jump between neighbours is ~3.8 m, with jumps over
  20 m).  Treat every frame as an independent snapshot.
* Ground height under labelled vehicles varies by roughly +/-0.8 m, so a flat
  road assumption is only a coarse approximation.
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from perception.radar.data_source import RadarDataSource, RadarDetection

VEHICLE_CLASSES = {"Car", "Bus", "Truck", "Van", "Trailer"}


@dataclass
class AstyxFrame:
    index: int
    image_path: str
    radar: np.ndarray                 # (N, 5)  X Y Z V_r Mag
    K: np.ndarray                     # (3, 3)
    T_cam_to_ref: np.ndarray          # (4, 4)
    gt: List[dict] = field(default_factory=list)   # vehicle labels only

    # --- geometry helpers -------------------------------------------------
    @property
    def cam_center(self) -> np.ndarray:
        return self.T_cam_to_ref[:3, 3]

    def ref_to_pixel(self, p_ref: np.ndarray) -> Optional[tuple]:
        """Project a point in the reference frame to (u, v); None if behind camera."""
        R, t = self.T_cam_to_ref[:3, :3], self.T_cam_to_ref[:3, 3]
        pc = R.T @ (np.asarray(p_ref, dtype=float) - t)
        if pc[2] <= 0.1:
            return None
        uvw = self.K @ pc
        return float(uvw[0] / uvw[2]), float(uvw[1] / uvw[2])

    def pixel_ray_ref(self, u: float, v: float) -> np.ndarray:
        """Unit ray direction (reference frame) through pixel (u, v)."""
        d_cam = np.linalg.inv(self.K) @ np.array([u, v, 1.0])
        d_ref = self.T_cam_to_ref[:3, :3] @ d_cam
        return d_ref / np.linalg.norm(d_ref)

    def pixel_to_ground(self, u: float, v: float, ground_z: float) -> Optional[np.ndarray]:
        """Intersect the pixel ray with the plane z = ground_z; None if above the horizon."""
        d = self.pixel_ray_ref(u, v)
        if d[2] >= -1e-6:
            return None
        s = (ground_z - self.cam_center[2]) / d[2]
        if s <= 0:
            return None
        return self.cam_center + s * d


def _read_radar_txt(path: str) -> np.ndarray:
    """Read ``X Y Z V_r Mag`` rows, skipping the blank line and header."""
    rows = []
    with open(path) as fh:
        for line in fh:
            parts = line.split()
            if len(parts) != 5:
                continue
            try:
                rows.append([float(v) for v in parts])
            except ValueError:
                continue  # header line
    return np.asarray(rows, dtype=float).reshape(-1, 5)


class AstyxDataset:
    def __init__(self, root: str) -> None:
        self.root = root
        meta = os.path.join(root, "dataset.json")
        if not os.path.isfile(meta):
            raise FileNotFoundError(
                f"{meta} not found - run scripts/fetch_astyx.sh to download the dataset"
            )
        with open(meta) as fh:
            self._index: Dict[str, dict] = json.load(fh)["data"]
        self.ids = sorted(self._index, key=int)

    def __len__(self) -> int:
        return len(self.ids)

    def frame(self, i: int) -> AstyxFrame:
        rec = self._index[self.ids[i]]
        p = lambda rel: os.path.join(self.root, rel)  # noqa: E731

        with open(p(rec["calibration"])) as fh:
            sensors = {s["sensor_uid"]: s["calib_data"] for s in json.load(fh)["sensors"]}
        cam = sensors["camera_front"]

        radar = _read_radar_txt(p(rec["radar_6455"]))

        with open(p(rec["groundtruth_obj3d"])) as fh:
            objs = json.load(fh)["objects"]
        gt = [o for o in objs if o["classname"] in VEHICLE_CLASSES]

        return AstyxFrame(
            index=int(self.ids[i]),
            image_path=p(rec["camera_front"]),
            radar=radar,
            K=np.array(cam["K"], dtype=float),
            T_cam_to_ref=np.array(cam["T_to_ref_COS"], dtype=float),
            gt=gt,
        )

    def __iter__(self):
        for i in range(len(self)):
            yield self.frame(i)


class AstyxRadarSource(RadarDataSource):
    """``RadarDataSource`` adapter: each integer 'timestamp' selects a frame index."""

    def __init__(self, root: str) -> None:
        self._ds = AstyxDataset(root)

    def get_detections(self, timestamp: float) -> List[RadarDetection]:
        i = int(round(timestamp))
        if not 0 <= i < len(self._ds):
            return []
        pts = self._ds.frame(i).radar
        out: List[RadarDetection] = []
        for k, (x, y, z, vr, mag) in enumerate(pts):
            r = math.sqrt(x * x + y * y + z * z)
            if r < 1e-6:
                continue
            out.append(
                RadarDetection(
                    timestamp=timestamp,
                    range=r,
                    azimuth=math.degrees(math.atan2(y, x)),
                    elevation=math.degrees(math.asin(max(-1.0, min(1.0, z / r)))),
                    radial_velocity=float(vr),
                    snr=float(mag),
                    detection_id=k,
                )
            )
        return out

    def reset(self) -> None:  # stateless
        return None

    @property
    def update_rate_hz(self) -> float:
        return 0.0  # offline dataset: frames have no timestamps

    @property
    def is_connected(self) -> bool:
        return True
