"""
calibration/radar_camera_calibration.py
========================================
Radar-to-camera extrinsic calibration.

Transformation model:
    P_camera = R * P_radar + t

Where:
    P_radar  : 3-D point in radar sensor frame  (X=fwd, Y=left, Z=up)
    P_camera : 3-D point in camera sensor frame  (X=right, Y=down, Z=fwd)
    R        : 3×3 rotation matrix
    t        : 3×1 translation vector (metres)

The extrinsic parameters account for the physical offset and rotation
between the radar mount and the camera mount on the vehicle.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class RadarCameraCalibration:
    """Extrinsic calibration between radar and camera frames.

    Attributes
    ----------
    R : np.ndarray  (3, 3)  Rotation matrix radar→camera
    t : np.ndarray  (3,)    Translation vector in metres
    """

    R: np.ndarray
    t: np.ndarray

    def __post_init__(self) -> None:
        self.R = np.asarray(self.R, dtype=np.float64).reshape(3, 3)
        self.t = np.asarray(self.t, dtype=np.float64).reshape(3)

    @property
    def T(self) -> np.ndarray:
        """4×4 homogeneous transformation matrix."""
        T = np.eye(4, dtype=np.float64)
        T[:3, :3] = self.R
        T[:3, 3] = self.t
        return T

    def radar_to_camera(self, p_radar: np.ndarray) -> np.ndarray:
        """Transform a 3-D point from radar frame to camera frame.

        Parameters
        ----------
        p_radar : (3,) or (3, N) array

        Returns
        -------
        p_camera : same shape as input
        """
        p_radar = np.asarray(p_radar, dtype=np.float64)
        if p_radar.ndim == 1:
            return self.R @ p_radar + self.t
        # (3, N)
        return self.R @ p_radar + self.t[:, np.newaxis]

    def camera_to_radar(self, p_camera: np.ndarray) -> np.ndarray:
        """Inverse transform: camera frame → radar frame."""
        p_camera = np.asarray(p_camera, dtype=np.float64)
        R_inv = self.R.T  # R is orthonormal
        if p_camera.ndim == 1:
            return R_inv @ (p_camera - self.t)
        return R_inv @ (p_camera - self.t[:, np.newaxis])

    def reprojection_residual(
        self,
        radar_points: np.ndarray,
        camera_points: np.ndarray,
    ) -> float:
        """Mean Euclidean distance between projected and measured camera points."""
        projected = self.radar_to_camera(radar_points.T).T
        residuals = np.linalg.norm(projected - camera_points, axis=1)
        return float(np.mean(residuals))


# ---------------------------------------------------------------------------
# Factory from config
# ---------------------------------------------------------------------------

def extrinsics_from_config(config: dict) -> RadarCameraCalibration:
    """Build RadarCameraCalibration from calibration.yaml dict."""
    R_list = config.get("rotation_matrix", [[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    t_list = config.get("translation_vector", [0.0, 0.0, 0.0])
    R = np.array(R_list, dtype=np.float64).reshape(3, 3)
    t = np.array(t_list, dtype=np.float64).reshape(3)
    return RadarCameraCalibration(R=R, t=t)


# ---------------------------------------------------------------------------
# Extrinsic calibration from point correspondences (stub)
# ---------------------------------------------------------------------------

def calibrate_from_correspondences(
    radar_points: np.ndarray,
    camera_points: np.ndarray,
) -> Optional[RadarCameraCalibration]:
    """Estimate R, t from 3-D point correspondences using SVD.

    Uses the Procrustes / Kabsch algorithm for rigid-body registration.

    Parameters
    ----------
    radar_points  : (N, 3) 3-D points in radar frame
    camera_points : (N, 3) 3-D points in camera frame

    Returns
    -------
    RadarCameraCalibration or None
    """
    if len(radar_points) < 3:
        logger.error("Need at least 3 point correspondences.")
        return None

    # Centre both point sets
    radar_mean = np.mean(radar_points, axis=0)
    camera_mean = np.mean(camera_points, axis=0)
    A = radar_points - radar_mean
    B = camera_points - camera_mean

    # SVD of cross-covariance
    H = A.T @ B
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # Ensure proper rotation (det = +1)
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    t = camera_mean - R @ radar_mean

    residual = np.mean(
        np.linalg.norm((R @ radar_points.T).T + t - camera_points, axis=1)
    )
    logger.info("Extrinsic calibration residual: %.4f m", residual)

    return RadarCameraCalibration(R=R, t=t)
