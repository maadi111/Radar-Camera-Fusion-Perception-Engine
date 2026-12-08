"""
coordinates/transformations.py
================================
Full coordinate transformation chain:

    radar polar (r, az, el)
        → radar Cartesian frame  (X_r, Y_r, Z_r)
        → camera frame           (X_c, Y_c, Z_c)    via R, t
        → image plane pixel      (u, v)              via K

Key public function:
    project_radar_to_image(radar_detection, calib_extr, calib_intr) -> (u, v)
"""

from __future__ import annotations

import math
import logging
from typing import Optional, Tuple

import numpy as np

from calibration.camera_calibration import CameraCalibration
from calibration.radar_camera_calibration import RadarCameraCalibration
from perception.radar.data_source import RadarDetection

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Step 1: Radar polar → radar Cartesian
# ---------------------------------------------------------------------------

def radar_polar_to_cartesian(
    r: float,
    az_deg: float,
    el_deg: float = 0.0,
) -> np.ndarray:
    """Convert FMCW radar polar measurement to Cartesian radar frame.

    Radar frame:  X = forward, Y = left, Z = up

    Parameters
    ----------
    r      : range in metres
    az_deg : azimuth in degrees (positive = left of boresight)
    el_deg : elevation in degrees (positive = above horizontal)

    Returns
    -------
    (3,) array [X_r, Y_r, Z_r] in metres
    """
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    x = r * math.cos(el) * math.cos(az)
    y = r * math.cos(el) * math.sin(az)
    z = r * math.sin(el)
    return np.array([x, y, z], dtype=np.float64)


# ---------------------------------------------------------------------------
# Step 2: Radar Cartesian → camera frame
# ---------------------------------------------------------------------------

def radar_to_camera_frame(
    p_radar: np.ndarray,
    extrinsics: RadarCameraCalibration,
) -> np.ndarray:
    """Transform point from radar frame to camera frame.

    P_camera = R * P_radar + t

    Parameters
    ----------
    p_radar     : (3,) array in radar frame
    extrinsics  : RadarCameraCalibration holding R, t

    Returns
    -------
    (3,) array [X_c, Y_c, Z_c] in camera frame
    """
    return extrinsics.radar_to_camera(p_radar)


# ---------------------------------------------------------------------------
# Step 3: Camera frame → image pixel
# ---------------------------------------------------------------------------

def camera_to_image_plane(
    p_camera: np.ndarray,
    intrinsics: CameraCalibration,
) -> Tuple[float, float]:
    """Project 3-D camera-frame point to image pixel via K.

    u = fx * X_c / Z_c + cx
    v = fy * Y_c / Z_c + cy

    Parameters
    ----------
    p_camera   : (3,) array [X_c, Y_c, Z_c]
    intrinsics : CameraCalibration with K

    Returns
    -------
    (u, v) pixel coordinates, or (-1, -1) if behind camera
    """
    X, Y, Z = p_camera
    if Z <= 0.0:
        logger.debug("Point is behind camera (Z=%.3f); returning (-1,-1).", Z)
        return (-1.0, -1.0)
    u = intrinsics.fx * X / Z + intrinsics.cx
    v = intrinsics.fy * Y / Z + intrinsics.cy
    return (float(u), float(v))


# ---------------------------------------------------------------------------
# Combined: radar detection → image pixel
# ---------------------------------------------------------------------------

def project_radar_to_image(
    detection: RadarDetection,
    extrinsics: RadarCameraCalibration,
    intrinsics: CameraCalibration,
) -> Tuple[float, float]:
    """Full chain: radar polar → image pixel.

    Steps:
        1. Polar (r, az, el) → radar Cartesian (X_r, Y_r, Z_r)
        2. Radar frame → camera frame via R, t
        3. Camera frame → pixel (u, v) via K

    Parameters
    ----------
    detection  : RadarDetection
    extrinsics : RadarCameraCalibration (R, t)
    intrinsics : CameraCalibration (K)

    Returns
    -------
    (u, v) pixel coordinates, or (-1, -1) if not in image
    """
    # Step 1
    p_radar = radar_polar_to_cartesian(
        detection.range,
        detection.azimuth,
        detection.elevation,
    )

    # Step 2
    p_camera = radar_to_camera_frame(p_radar, extrinsics)

    # Step 3
    u, v = camera_to_image_plane(p_camera, intrinsics)

    if not intrinsics.is_in_image(u, v):
        logger.debug(
            "Projected radar point outside image bounds: (%.1f, %.1f)", u, v
        )

    return (u, v)


# ---------------------------------------------------------------------------
# Batch versions
# ---------------------------------------------------------------------------

def project_radar_detections_to_image(
    detections: list,
    extrinsics: RadarCameraCalibration,
    intrinsics: CameraCalibration,
) -> list:
    """Batch project all detections; returns list of (u, v) tuples."""
    return [
        project_radar_to_image(d, extrinsics, intrinsics)
        for d in detections
    ]


def world_to_bev_pixels(
    x_world: float,
    y_world: float,
    bev_center: Tuple[float, float],
    scale_px_per_m: float = 5.0,
) -> Tuple[int, int]:
    """Convert world (x_fwd, y_left) to BEV image pixel.

    Parameters
    ----------
    x_world        : forward distance (metres)
    y_world        : lateral distance (metres, positive=left)
    bev_center     : (cx, cy) pixel centre of the BEV canvas
    scale_px_per_m : pixels per metre

    Returns
    -------
    (px_x, px_y) integer pixel coordinates in the BEV image
    """
    # Forward = up on BEV canvas
    px_x = int(bev_center[0] - y_world * scale_px_per_m)   # lateral: right on screen
    px_y = int(bev_center[1] - x_world * scale_px_per_m)   # forward: up on screen
    return (px_x, px_y)
