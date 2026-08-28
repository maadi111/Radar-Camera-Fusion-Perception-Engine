"""
fusion/fusion_engine.py

FusionEngine orchestrates per-timestep EKF predict → camera update →
radar update for every active object, maintaining a FusedObjectState for
each one.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray

from fusion.ekf import ExtendedKalmanFilter, SourceStatus


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class FusedObjectState:
    """
    Complete fused state for a single tracked object.

    Attributes
    ----------
    object_id       : stable track identifier (anchored to camera track_id)
    class_id        : object class (0 = car, …)
    position        : (x, y, z=0) world-plane position (metres)
    velocity        : (vx, vy)    world-plane velocity  (m·s⁻¹)
    range           : Euclidean range from sensor origin (metres)
    covariance      : 4×4 state covariance matrix
    source          : which sensor(s) contributed this cycle
    track_age       : number of update cycles this track has existed
    track_confidence: float in [0, 1] — decays when prediction-only
    trajectory      : list of (timestamp, x, y) history tuples
    last_update_time: wall-clock or simulation timestamp of last measurement
    """

    object_id: int
    class_id: int = 0
    position: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    velocity: Tuple[float, float] = (0.0, 0.0)
    range: float = 0.0
    covariance: NDArray = field(default_factory=lambda: np.eye(4))
    source: SourceStatus = SourceStatus.PREDICTION_ONLY
    track_age: int = 0
    track_confidence: float = 1.0
    trajectory: List[Tuple[float, float, float]] = field(default_factory=list)
    last_update_time: float = 0.0


# ---------------------------------------------------------------------------
# FusionEngine
# ---------------------------------------------------------------------------

class FusionEngine:
    """
    Per-object EKF fusion engine.

    Usage
    -----
    engine = FusionEngine()
    for each timestep:
        fused_states = engine.step(camera_dets, radar_dets, aligned_pairs)
    """

    def __init__(
        self,
        sigma_ax: float = 1.5,
        sigma_ay: float = 1.5,
        camera_pos_noise: float = 2.0,
        radar_range_noise: float = 0.5,
        radar_az_noise_deg: float = 1.5,
        max_prediction_steps: int = 10,
        confidence_decay: float = 0.85,
        min_confidence: float = 0.1,
    ) -> None:
        """
        Parameters
        ----------
        sigma_ax/ay             : process-noise acceleration std-dev
        camera_pos_noise        : camera measurement std-dev (m)
        radar_range_noise       : radar range std-dev (m)
        radar_az_noise_deg      : radar azimuth std-dev (degrees)
        max_prediction_steps    : coasting steps before track is marked dead
        confidence_decay        : multiplicative decay per prediction-only step
        min_confidence          : threshold below which track is deactivated
        """
        self._ekf_params = dict(
            sigma_ax=sigma_ax,
            sigma_ay=sigma_ay,
            camera_pos_noise=camera_pos_noise,
            radar_range_noise=radar_range_noise,
            radar_az_noise_deg=radar_az_noise_deg,
        )
        self.max_prediction_steps = max_prediction_steps
        self.confidence_decay = confidence_decay
        self.min_confidence = min_confidence

        # object_id → EKF instance
        self._filters: Dict[int, ExtendedKalmanFilter] = {}
        # object_id → FusedObjectState
        self._states: Dict[int, FusedObjectState] = {}
        # monotonically increasing internal ID for radar-only tracks
        self._next_id: int = 1

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def step(
        self,
        timestamp: float,
        dt: float,
        camera_dets: Sequence,        # list of Detection (from camera/detector.py)
        radar_dets: Sequence,          # list of RadarDetection (from radar/data_source.py)
        associations: Sequence[Tuple[int, int]],  # (camera_track_id, radar_det_idx)
        camera_world_positions: Optional[Dict[int, Tuple[float, float]]] = None,
    ) -> List[FusedObjectState]:
        """
        Run one fusion step.

        Parameters
        ----------
        timestamp           : current time (seconds)
        dt                  : elapsed since previous step (seconds)
        camera_dets         : list of Detection objects from camera tracker
        radar_dets          : list of RadarDetection objects from radar
        associations        : list of (camera_track_id, radar_det_index) pairs
                              produced by the Hungarian matcher
        camera_world_positions : optional dict mapping camera track_id →
                              (world_x, world_y) so the engine does not
                              need to reproject internally; if None the
                              engine uses bbox_center as a proxy

        Returns
        -------
        list of FusedObjectState for all currently active objects
        """
        if dt <= 0.0:
            dt = 1e-3  # guard against zero dt

        # ---- 1. Predict all existing filters --------------------------------
        for obj_id, ekf in self._filters.items():
            ekf.predict(dt)

        # ---- 2. Build lookup tables -----------------------------------------
        cam_by_track_id: Dict[int, object] = {d.track_id: d for d in camera_dets}
        radar_used: set = set()

        # Map: camera track_id → radar detection index
        cam_to_radar: Dict[int, int] = {c: r for c, r in associations}

        # ---- 3. Process camera detections (primary anchor) ------------------
        for cam_det in camera_dets:
            tid = cam_det.track_id
            if tid not in self._filters:
                self._spawn_from_camera(tid, cam_det, camera_world_positions)

            ekf = self._filters[tid]
            state = self._states[tid]

            # Camera measurement
            wx, wy = self._camera_world_pos(cam_det, camera_world_positions)
            ekf.update_camera(wx, wy)

            # Fused radar measurement if associated
            if tid in cam_to_radar:
                rad_idx = cam_to_radar[tid]
                if 0 <= rad_idx < len(radar_dets):
                    rd = radar_dets[rad_idx]
                    ekf.update_radar(rd.range, rd.azimuth_deg)
                    radar_used.add(rad_idx)

            self._refresh_state(state, ekf, timestamp, cam_det.class_id)

        # ---- 4. Process unassociated radar detections -----------------------
        for i, rd in enumerate(radar_dets):
            if i in radar_used:
                continue  # already fused with a camera track
            # Spawn or update a radar-only track
            obj_id = self._find_or_spawn_radar_track(rd, timestamp)
            ekf = self._filters[obj_id]
            ekf.update_radar(rd.range, rd.azimuth_deg)
            self._refresh_state(self._states[obj_id], ekf, timestamp, class_id=0)

        # ---- 5. Age & deactivate prediction-only tracks ---------------------
        dead = []
        for obj_id, state in self._states.items():
            ekf = self._filters[obj_id]
            if ekf.source == SourceStatus.PREDICTION_ONLY:
                state.track_confidence *= self.confidence_decay
                state.source = SourceStatus.PREDICTION_ONLY
                if (
                    state.track_confidence < self.min_confidence
                    or ekf._steps_since_update > self.max_prediction_steps
                ):
                    dead.append(obj_id)

        for obj_id in dead:
            del self._filters[obj_id]
            del self._states[obj_id]

        # ---- 6. Return current states ---------------------------------------
        return list(self._states.values())

    def process_sequence(
        self,
        frames: Sequence[Dict],
        dt: float = 0.1,
    ) -> List[List[FusedObjectState]]:
        """
        Convenience method to process a list of frame dicts.

        Each frame dict should contain keys:
            'timestamp'   : float
            'camera_dets' : list[Detection]
            'radar_dets'  : list[RadarDetection]
            'associations': list[(int, int)]   (from Hungarian matcher)
            'camera_world_positions' : dict[int, (float, float)] | None

        Returns list of per-frame FusedObjectState lists.
        """
        results: List[List[FusedObjectState]] = []
        prev_ts: Optional[float] = None
        for frame in frames:
            ts = float(frame.get("timestamp", 0.0))
            frame_dt = (ts - prev_ts) if prev_ts is not None else dt
            states = self.step(
                timestamp=ts,
                dt=frame_dt,
                camera_dets=frame.get("camera_dets", []),
                radar_dets=frame.get("radar_dets", []),
                associations=frame.get("associations", []),
                camera_world_positions=frame.get("camera_world_positions", None),
            )
            results.append(states)
            prev_ts = ts
        return results

    def reset(self) -> None:
        """Clear all tracks and filters."""
        self._filters.clear()
        self._states.clear()

    @property
    def active_tracks(self) -> List[int]:
        """Return list of currently active object IDs."""
        return list(self._states.keys())

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _spawn_from_camera(
        self,
        track_id: int,
        cam_det,
        camera_world_positions: Optional[Dict[int, Tuple[float, float]]],
    ) -> None:
        wx, wy = self._camera_world_pos(cam_det, camera_world_positions)
        x0 = np.array([wx, wy, 0.0, 0.0])
        P0 = np.diag([4.0, 4.0, 16.0, 16.0])
        ekf = ExtendedKalmanFilter(x0=x0, P0=P0, **self._ekf_params)
        self._filters[track_id] = ekf
        state = FusedObjectState(
            object_id=track_id,
            class_id=getattr(cam_det, "class_id", 0),
            position=(wx, wy, 0.0),
            velocity=(0.0, 0.0),
            range=math.sqrt(wx**2 + wy**2),
            covariance=P0.copy(),
            source=SourceStatus.PREDICTION_ONLY,
            track_age=0,
            track_confidence=1.0,
            trajectory=[],
            last_update_time=0.0,
        )
        self._states[track_id] = state

    def _find_or_spawn_radar_track(self, rd, timestamp: float) -> int:
        """
        Match radar detection to existing radar-only track or spawn a new one.

        Simple nearest-neighbour gating in range/azimuth.
        """
        best_id: Optional[int] = None
        best_dist = float("inf")

        rd_pos = _radar_to_xy(rd.range, rd.azimuth_deg)

        for obj_id, ekf in self._filters.items():
            if obj_id in self._states:
                state = self._states[obj_id]
                if state.source not in (
                    SourceStatus.RADAR_ONLY,
                    SourceStatus.PREDICTION_ONLY,
                ):
                    continue  # camera-anchored tracks handled separately
            ex, ey = ekf.position
            d = math.sqrt((ex - rd_pos[0])**2 + (ey - rd_pos[1])**2)
            if d < best_dist and d < 5.0:  # 5 m gate
                best_dist = d
                best_id = obj_id

        if best_id is not None:
            return best_id

        # Spawn new radar-only track
        new_id = self._next_id
        self._next_id += 1
        x0 = np.array([rd_pos[0], rd_pos[1], 0.0, 0.0])
        P0 = np.diag([2.0, 2.0, 25.0, 25.0])
        ekf = ExtendedKalmanFilter(x0=x0, P0=P0, **self._ekf_params)
        self._filters[new_id] = ekf
        self._states[new_id] = FusedObjectState(
            object_id=new_id,
            class_id=0,
            position=(rd_pos[0], rd_pos[1], 0.0),
            velocity=(0.0, 0.0),
            range=rd.range,
            covariance=P0.copy(),
            source=SourceStatus.RADAR_ONLY,
            track_age=0,
            track_confidence=0.7,
            trajectory=[],
            last_update_time=timestamp,
        )
        return new_id

    @staticmethod
    def _camera_world_pos(
        cam_det,
        camera_world_positions: Optional[Dict[int, Tuple[float, float]]],
    ) -> Tuple[float, float]:
        """
        Resolve world position from camera detection.

        Priority:
        1. Externally supplied camera_world_positions dict.
        2. bbox_center used as (u, v) proxy scaled to ~world coords.
        """
        tid = getattr(cam_det, "track_id", -1)
        if camera_world_positions and tid in camera_world_positions:
            return camera_world_positions[tid]
        # Fallback: treat bbox_center as rough world proxy (scaled)
        bc = getattr(cam_det, "bbox_center", (0.0, 0.0))
        # Very rough: 1 pixel ≈ 0.05 m at reference distance
        return float(bc[0]) * 0.05, float(bc[1]) * 0.05

    @staticmethod
    def _refresh_state(
        state: FusedObjectState,
        ekf: ExtendedKalmanFilter,
        timestamp: float,
        class_id: int,
    ) -> None:
        """Update FusedObjectState from EKF internals."""
        px, py = ekf.position
        vx, vy = ekf.velocity
        state.position = (px, py, 0.0)
        state.velocity = (vx, vy)
        state.range = ekf.range_estimate
        state.covariance = ekf.P.copy()
        state.source = ekf.source
        state.track_age += 1
        state.class_id = class_id
        state.last_update_time = timestamp
        if ekf.source != SourceStatus.PREDICTION_ONLY:
            state.track_confidence = min(1.0, state.track_confidence + 0.1)
        state.trajectory.append((timestamp, px, py))
        # Cap trajectory length
        if len(state.trajectory) > 200:
            state.trajectory = state.trajectory[-200:]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _radar_to_xy(range_m: float, azimuth_deg: float) -> Tuple[float, float]:
    """Convert radar polar (range, azimuth_deg) → Cartesian (x, y)."""
    az = math.radians(azimuth_deg)
    return range_m * math.cos(az), range_m * math.sin(az)
