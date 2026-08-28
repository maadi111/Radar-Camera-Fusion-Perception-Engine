"""
calibration/calibration_utils.py
==================================
Utility functions for calibration data I/O and geometric helpers.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import yaml

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# YAML I/O
# ---------------------------------------------------------------------------

def load_calibration_yaml(path: str) -> Dict[str, Any]:
    """Load a YAML calibration file and return as a dict."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Calibration file not found: {path}")
    with p.open("r") as f:
        data = yaml.safe_load(f)
    logger.debug("Loaded calibration from %s", path)
    return data or {}


def save_calibration_yaml(data: Dict[str, Any], path: str) -> None:
    """Write calibration data dict to YAML file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w") as f:
        yaml.dump(data, f, default_flow_style=False)
    logger.info("Saved calibration to %s", path)


def load_all_configs(config_dir: str = "configs") -> Dict[str, Any]:
    """Load camera, radar, calibration, and fusion configs into one dict."""
    cfg: Dict[str, Any] = {}
    for name in ("camera", "radar", "calibration", "fusion"):
        path = Path(config_dir) / f"{name}.yaml"
        try:
            cfg[name] = load_calibration_yaml(str(path))
        except FileNotFoundError:
            logger.warning("Config not found: %s — using defaults.", path)
            cfg[name] = {}
    return cfg


# ---------------------------------------------------------------------------
# Rodrigues rotation
# ---------------------------------------------------------------------------

def rodrigues_to_matrix(rvec: np.ndarray) -> np.ndarray:
    """Convert Rodrigues rotation vector to 3×3 rotation matrix.

    Uses the Rodrigues formula:
        R = I*cos(θ) + (1-cos(θ))*n*nᵀ + sin(θ)*[n]×
    where θ = ‖rvec‖ and n = rvec/θ.
    """
    rvec = np.asarray(rvec, dtype=np.float64).reshape(3)
    theta = np.linalg.norm(rvec)
    if theta < 1e-9:
        return np.eye(3, dtype=np.float64)
    n = rvec / theta
    K_skew = np.array(
        [[0.0, -n[2], n[1]],
         [n[2], 0.0, -n[0]],
         [-n[1], n[0], 0.0]],
        dtype=np.float64,
    )
    R = (
        np.eye(3) * math.cos(theta)
        + (1.0 - math.cos(theta)) * np.outer(n, n)
        + math.sin(theta) * K_skew
    )
    return R


def matrix_to_rodrigues(R: np.ndarray) -> np.ndarray:
    """Convert 3×3 rotation matrix to Rodrigues vector."""
    R = np.asarray(R, dtype=np.float64)
    # Rodrigues: θ = arccos((tr(R)-1)/2), n from skew-symmetric part
    trace = float(np.trace(R))
    cos_theta = (trace - 1.0) / 2.0
    cos_theta = float(np.clip(cos_theta, -1.0, 1.0))
    theta = math.acos(cos_theta)
    if theta < 1e-9:
        return np.zeros(3, dtype=np.float64)
    skew = (R - R.T) / (2.0 * math.sin(theta))
    n = np.array([skew[2, 1], skew[0, 2], skew[1, 0]], dtype=np.float64)
    return n * theta


# ---------------------------------------------------------------------------
# Projection helpers
# ---------------------------------------------------------------------------

def build_projection_matrix(
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """Build 3×4 camera projection matrix P = K [R | t]."""
    Rt = np.hstack([R, t.reshape(3, 1)])
    return K @ Rt


def project_point(
    P_matrix: np.ndarray,
    point_3d: np.ndarray,
) -> Tuple[float, float]:
    """Project 3-D world point through 3×4 projection matrix."""
    p_hom = np.append(point_3d, 1.0)
    proj = P_matrix @ p_hom
    if abs(proj[2]) < 1e-9:
        return (-1.0, -1.0)
    u = proj[0] / proj[2]
    v = proj[1] / proj[2]
    return (float(u), float(v))


def normalise_rotation(R: np.ndarray) -> np.ndarray:
    """Project rotation matrix onto SO(3) via SVD (nearest proper rotation)."""
    U, _, Vt = np.linalg.svd(R)
    R_norm = U @ Vt
    if np.linalg.det(R_norm) < 0:
        U[:, -1] *= -1
        R_norm = U @ Vt
    return R_norm
