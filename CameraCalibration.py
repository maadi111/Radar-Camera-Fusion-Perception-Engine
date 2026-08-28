"""
calibration/camera_calibration.py
===================================
Camera intrinsic calibration.

Provides the standard pinhole camera model:
    K = [[fx,  0, cx],
         [ 0, fy, cy],
         [ 0,  0,  1]]

The full OpenCV checkerboard calibration workflow is documented and
stubbed — in production, run ``calibrate_from_images`` with a
calibration image directory.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class CameraCalibration:
    """Camera intrinsic parameters.

    Attributes
    ----------
    fx, fy  : float   Focal lengths (pixels)
    cx, cy  : float   Principal point (pixels)
    dist_coeffs : np.ndarray  (k1,k2,p1,p2,k3) distortion coefficients
    image_width, image_height : int
    """

    fx: float
    fy: float
    cx: float
    cy: float
    dist_coeffs: np.ndarray = field(default_factory=lambda: np.zeros(5))
    image_width: int = 1280
    image_height: int = 720

    @property
    def K(self) -> np.ndarray:
        """3×3 intrinsic matrix."""
        return np.array(
            [[self.fx, 0.0, self.cx],
             [0.0, self.fy, self.cy],
             [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )

    @property
    def K_inv(self) -> np.ndarray:
        """Inverse of K (pixel → normalised coordinates)."""
        return np.linalg.inv(self.K)

    def project(self, point_3d: np.ndarray) -> Tuple[float, float]:
        """Project a 3-D camera-frame point to image pixel (u, v).

        Parameters
        ----------
        point_3d : (3,) array  [X, Y, Z] in camera frame (Z > 0 forward)

        Returns
        -------
        (u, v) pixel coordinates  (float)
        """
        X, Y, Z = point_3d
        if Z <= 0.0:
            return (-1.0, -1.0)
        u = self.fx * X / Z + self.cx
        v = self.fy * Y / Z + self.cy
        return (float(u), float(v))

    def unproject(
        self,
        u: float,
        v: float,
        depth: float,
    ) -> np.ndarray:
        """Back-project pixel (u,v) at depth Z to camera-frame 3-D point."""
        X = (u - self.cx) * depth / self.fx
        Y = (v - self.cy) * depth / self.fy
        return np.array([X, Y, depth], dtype=np.float64)

    def is_in_image(self, u: float, v: float) -> bool:
        return 0 <= u < self.image_width and 0 <= v < self.image_height


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def intrinsics_from_config(config: dict) -> CameraCalibration:
    """Build CameraCalibration from a parsed camera.yaml or calibration.yaml dict.

    Accepts either top-level keys (fx, fy, ...) or nested under 'intrinsics'
    or 'camera_intrinsics'.
    """
    # Try nested keys first
    intr = config.get("intrinsics") or config.get("camera_intrinsics") or config
    fx = float(intr.get("fx", 800.0))
    fy = float(intr.get("fy", 800.0))
    cx = float(intr.get("cx", 640.0))
    cy = float(intr.get("cy", 360.0))
    dist = intr.get("dist_coeffs", [0.0, 0.0, 0.0, 0.0, 0.0])
    dist = np.array(dist, dtype=np.float64)

    w = int(intr.get("image_width", config.get("image_width", 1280)))
    h = int(intr.get("image_height", config.get("image_height", 720)))

    return CameraCalibration(
        fx=fx, fy=fy, cx=cx, cy=cy, dist_coeffs=dist,
        image_width=w, image_height=h,
    )


# ---------------------------------------------------------------------------
# OpenCV checkerboard calibration workflow (stub)
# ---------------------------------------------------------------------------

def calibrate_from_images(
    image_paths: List[str],
    board_size: Tuple[int, int] = (9, 6),
    square_size_m: float = 0.025,
) -> Optional[CameraCalibration]:
    """Calibrate camera from checkerboard images.

    STUB — requires OpenCV with calib3d module.

    Parameters
    ----------
    image_paths   : list of file paths to calibration images
    board_size    : (cols, rows) inner corner count
    square_size_m : physical size of one square

    Returns
    -------
    CameraCalibration or None if calibration fails
    """
    try:
        import cv2  # type: ignore
    except ImportError:
        logger.error("OpenCV not available for checkerboard calibration.")
        return None

    objp = np.zeros((board_size[0] * board_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:board_size[0], 0:board_size[1]].T.reshape(-1, 2)
    objp *= square_size_m

    obj_points: list = []
    img_points: list = []
    img_shape: Optional[Tuple[int, int]] = None

    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            logger.warning("Could not read calibration image: %s", path)
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if img_shape is None:
            img_shape = gray.shape[::-1]

        ret, corners = cv2.findChessboardCorners(gray, board_size, None)
        if ret:
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            obj_points.append(objp)
            img_points.append(corners2)

    if len(obj_points) < 5:
        logger.error("Not enough valid calibration images (%d).", len(obj_points))
        return None

    ret, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        obj_points, img_points, img_shape, None, None
    )
    logger.info("Calibration RMS reprojection error: %.4f px", ret)

    return CameraCalibration(
        fx=float(K[0, 0]),
        fy=float(K[1, 1]),
        cx=float(K[0, 2]),
        cy=float(K[1, 2]),
        dist_coeffs=dist.flatten(),
        image_width=img_shape[0] if img_shape else 1280,
        image_height=img_shape[1] if img_shape else 720,
    )
