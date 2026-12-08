"""
fusion/ekf.py

Extended Kalman Filter for camera + FMCW-radar fusion.

State vector
------------
    x = [p_x, p_y, v_x, v_y]^T      (world-plane, metres / m·s⁻¹)

Constant-velocity motion model
-------------------------------
    F(dt) = [[1, 0, dt, 0],
             [0, 1,  0, dt],
             [0, 0,  1,  0],
             [0, 0,  0,  1]]

Measurement models
------------------
Camera  →  [p_x, p_y]           (linear)
Radar   →  [range, azimuth_rad] (nonlinear → EKF linearisation)
"""

from __future__ import annotations

import math
from enum import Enum, auto
from typing import Tuple

import numpy as np
from numpy.typing import NDArray


# ---------------------------------------------------------------------------
# Source-status enum (also re-exported from fusion/__init__.py)
# ---------------------------------------------------------------------------

class SourceStatus(Enum):
    """Which sensor(s) contributed to the current filter update cycle."""
    CAMERA_ONLY    = auto()
    RADAR_ONLY     = auto()
    CAMERA_RADAR   = auto()
    PREDICTION_ONLY = auto()


# ---------------------------------------------------------------------------
# EKF implementation
# ---------------------------------------------------------------------------

class ExtendedKalmanFilter:
    """
    EKF fusing camera (linear position) and radar (nonlinear range/azimuth)
    measurements for a single tracked object.

    Parameters
    ----------
    x0 : initial state [p_x, p_y, v_x, v_y]
    P0 : initial covariance 4×4
    sigma_ax, sigma_ay : process-noise accelerations (m·s⁻²)
    camera_pos_noise   : std-dev of camera position measurement (m)
    radar_range_noise  : std-dev of radar range measurement (m)
    radar_az_noise_deg : std-dev of radar azimuth measurement (deg)
    """

    # state indices
    _PX, _PY, _VX, _VY = 0, 1, 2, 3

    def __init__(
        self,
        x0: NDArray | None = None,
        P0: NDArray | None = None,
        sigma_ax: float = 1.0,
        sigma_ay: float = 1.0,
        camera_pos_noise: float = 2.0,
        radar_range_noise: float = 0.5,
        radar_az_noise_deg: float = 1.5,
    ) -> None:
        self.x: NDArray = (
            np.zeros(4) if x0 is None else np.asarray(x0, dtype=float).copy()
        )
        self.P: NDArray = (
            np.eye(4) * 100.0 if P0 is None else np.asarray(P0, dtype=float).copy()
        )
        self.sigma_ax = sigma_ax
        self.sigma_ay = sigma_ay

        # Camera measurement noise  R_cam  (2×2)
        self.R_cam: NDArray = np.diag([camera_pos_noise**2, camera_pos_noise**2])

        # Radar measurement noise  R_rad  (2×2)
        az_rad = math.radians(radar_az_noise_deg)
        self.R_rad: NDArray = np.diag([radar_range_noise**2, az_rad**2])

        # Source status updated each cycle
        self.source: SourceStatus = SourceStatus.PREDICTION_ONLY

        # Number of steps since last real measurement
        self._steps_since_update: int = 0

    # ------------------------------------------------------------------
    # Motion model
    # ------------------------------------------------------------------

    @staticmethod
    def _F(dt: float) -> NDArray:
        """Constant-velocity state-transition matrix."""
        return np.array(
            [
                [1.0, 0.0,  dt, 0.0],
                [0.0, 1.0, 0.0,  dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )

    def _Q(self, dt: float) -> NDArray:
        """
        Discrete process-noise covariance from continuous white-noise
        acceleration model (Singer model, diagonal axes).

            Q = G · diag(σ_ax², σ_ay²) · Gᵀ
            G = [dt²/2, 0, dt, 0; 0, dt²/2, 0, dt]ᵀ  (reshaped to 4×2)
        """
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt

        q_x = self.sigma_ax**2
        q_y = self.sigma_ay**2

        Q = np.array(
            [
                [dt4 / 4 * q_x,           0.0, dt3 / 2 * q_x,           0.0],
                [          0.0, dt4 / 4 * q_y,           0.0, dt3 / 2 * q_y],
                [dt3 / 2 * q_x,           0.0,   dt2 * q_x,             0.0],
                [          0.0, dt3 / 2 * q_y,           0.0,   dt2 * q_y],
            ]
        )
        return Q

    # ------------------------------------------------------------------
    # Predict
    # ------------------------------------------------------------------

    def predict(self, dt: float) -> Tuple[NDArray, NDArray]:
        """
        Propagate state forward by *dt* seconds.

        Returns
        -------
        x_pred : (4,)  predicted state
        P_pred : (4,4) predicted covariance
        """
        if dt <= 0.0:
            return self.x.copy(), self.P.copy()

        F = self._F(dt)
        Q = self._Q(dt)

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.source = SourceStatus.PREDICTION_ONLY
        self._steps_since_update += 1
        return self.x.copy(), self.P.copy()

    # ------------------------------------------------------------------
    # Camera update  (linear measurement: z = [p_x, p_y])
    # ------------------------------------------------------------------

    def update_camera(
        self,
        z_x: float,
        z_y: float,
        R_override: NDArray | None = None,
    ) -> Tuple[NDArray, NDArray]:
        """
        Incorporate camera position measurement.

        Parameters
        ----------
        z_x, z_y   : measured world-plane position (metres)
        R_override : optional 2×2 measurement noise override

        Returns
        -------
        x_upd : updated state
        P_upd : updated covariance
        """
        H = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ]
        )
        R = self.R_cam if R_override is None else R_override
        z = np.array([z_x, z_y])

        self._apply_update(z, H, R, innovation_wrap_idx=None)

        # Mark source
        if self.source == SourceStatus.RADAR_ONLY:
            self.source = SourceStatus.CAMERA_RADAR
        else:
            self.source = SourceStatus.CAMERA_ONLY
        self._steps_since_update = 0
        return self.x.copy(), self.P.copy()

    # ------------------------------------------------------------------
    # Radar update  (nonlinear: z = [range, azimuth_rad])
    # ------------------------------------------------------------------

    def _h_radar(self, x: NDArray) -> NDArray:
        """Nonlinear radar measurement function h(x)."""
        px, py = x[self._PX], x[self._PY]
        r = math.sqrt(px**2 + py**2)
        az = math.atan2(py, px)  # azimuth in world frame, radians
        return np.array([r, az])

    def _H_radar_jacobian(self, x: NDArray) -> NDArray:
        """
        Jacobian  ∂h/∂x  evaluated at current state estimate.

            ∂r/∂px  =  px/r
            ∂r/∂py  =  py/r
            ∂az/∂px = -py/r²
            ∂az/∂py =  px/r²
        Velocity rows are zero (range/azimuth don't depend directly on v).
        """
        px, py = x[self._PX], x[self._PY]
        r2 = px**2 + py**2
        r = math.sqrt(r2) if r2 > 1e-9 else 1e-5

        return np.array(
            [
                [px / r,  py / r,  0.0, 0.0],
                [-py / r2, px / r2, 0.0, 0.0],
            ]
        )

    def update_radar(
        self,
        z_range: float,
        z_azimuth_deg: float,
        R_override: NDArray | None = None,
    ) -> Tuple[NDArray, NDArray]:
        """
        Incorporate radar range/azimuth measurement.

        Parameters
        ----------
        z_range        : measured slant range (metres)
        z_azimuth_deg  : measured azimuth (degrees, world frame)
        R_override     : optional 2×2 measurement noise override

        Returns
        -------
        x_upd : updated state
        P_upd : updated covariance
        """
        z_az_rad = math.radians(z_azimuth_deg)
        z = np.array([z_range, z_az_rad])
        R = self.R_rad if R_override is None else R_override

        # EKF linearisation about current state
        H = self._H_radar_jacobian(self.x)
        self._apply_update(z, H, R, innovation_wrap_idx=1, h_x=self._h_radar(self.x))

        # Mark source
        if self.source == SourceStatus.CAMERA_ONLY:
            self.source = SourceStatus.CAMERA_RADAR
        else:
            self.source = SourceStatus.RADAR_ONLY
        self._steps_since_update = 0
        return self.x.copy(), self.P.copy()

    # ------------------------------------------------------------------
    # Generic update kernel (shared by camera and radar)
    # ------------------------------------------------------------------

    def _apply_update(
        self,
        z: NDArray,
        H: NDArray,
        R: NDArray,
        innovation_wrap_idx: int | None,
        h_x: NDArray | None = None,
    ) -> None:
        """
        Standard EKF correction step:

            S = H P Hᵀ + R
            K = P Hᵀ S⁻¹
            y = z − h(x)          (with optional angle wrapping)
            x ← x + K y
            P ← (I − K H) P

        Parameters
        ----------
        innovation_wrap_idx : index in the innovation vector whose value
                              should be wrapped to (−π, π].  None = no wrap.
        h_x                 : predicted measurement h(x).  Required for nonlinear
                              models (radar); defaults to H @ x, which is only
                              exact for the linear camera model.
        """
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)

        # Innovation y = z - h(x).  H @ x equals h(x) only for the linear camera
        # model; for radar (range/azimuth) the caller must pass the nonlinear h(x),
        # otherwise the predicted azimuth collapses to 0 for every target.
        if h_x is None:
            h_x = H @ self.x
        y = z - h_x

        # Wrap azimuth innovation to (−π, π]
        if innovation_wrap_idx is not None:
            y[innovation_wrap_idx] = _wrap_to_pi(y[innovation_wrap_idx])

        self.x = self.x + K @ y
        I_KH = np.eye(self.P.shape[0]) - K @ H
        # Joseph form for numerical stability
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T

    # ------------------------------------------------------------------
    # Convenience
    # ------------------------------------------------------------------

    @property
    def position(self) -> NDArray:
        """Current position estimate [p_x, p_y] in metres."""
        return self.x[[self._PX, self._PY]].copy()

    @property
    def velocity(self) -> NDArray:
        """Current velocity estimate [v_x, v_y] in m·s⁻¹."""
        return self.x[[self._VX, self._VY]].copy()

    @property
    def range_estimate(self) -> float:
        """Euclidean range from origin (radar) to current position."""
        px, py = self.x[self._PX], self.x[self._PY]
        return float(math.sqrt(px**2 + py**2))

    def get_state(self) -> Tuple[NDArray, NDArray]:
        """Return (x, P) copies."""
        return self.x.copy(), self.P.copy()

    def set_state(self, x: NDArray, P: NDArray) -> None:
        """Directly overwrite state (e.g. re-initialisation)."""
        self.x = np.asarray(x, dtype=float).copy()
        self.P = np.asarray(P, dtype=float).copy()

    def __repr__(self) -> str:
        return (
            f"ExtendedKalmanFilter("
            f"x={self.x}, source={self.source.name})"
        )


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _wrap_to_pi(angle: float) -> float:
    """Wrap *angle* (radians) to the interval (−π, π]."""
    return float((angle + math.pi) % (2 * math.pi) - math.pi)
