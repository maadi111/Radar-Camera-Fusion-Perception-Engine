"""
fusion/kalman.py
Base LinearKalmanFilter used as a building block by the EKF.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class LinearKalmanFilter:
    """
    Standard linear Kalman filter with constant matrices F, H, Q, R.

    State vector length *n* and measurement vector length *m* are inferred
    from the shapes of the matrices supplied at construction.

    Attributes
    ----------
    x : NDArray[float]  shape (n,)   – state estimate
    P : NDArray[float]  shape (n, n) – state covariance
    F : NDArray[float]  shape (n, n) – state-transition matrix
    H : NDArray[float]  shape (m, n) – measurement matrix
    Q : NDArray[float]  shape (n, n) – process-noise covariance
    R : NDArray[float]  shape (m, m) – measurement-noise covariance
    """

    def __init__(
        self,
        F: NDArray,
        H: NDArray,
        Q: NDArray,
        R: NDArray,
        x0: NDArray | None = None,
        P0: NDArray | None = None,
    ) -> None:
        """
        Parameters
        ----------
        F  : state-transition matrix  (n × n)
        H  : measurement matrix       (m × n)
        Q  : process-noise covariance (n × n)
        R  : measurement-noise cov    (m × m)
        x0 : initial state vector     (n,)     – zeros if None
        P0 : initial state covariance (n × n)  – 100·I if None
        """
        self.F = np.asarray(F, dtype=float)
        self.H = np.asarray(H, dtype=float)
        self.Q = np.asarray(Q, dtype=float)
        self.R = np.asarray(R, dtype=float)

        n = self.F.shape[0]
        self.x: NDArray = np.zeros(n) if x0 is None else np.asarray(x0, dtype=float).copy()
        self.P: NDArray = np.eye(n) * 100.0 if P0 is None else np.asarray(P0, dtype=float).copy()

    # ------------------------------------------------------------------
    # Core steps
    # ------------------------------------------------------------------

    def predict(self, F: NDArray | None = None, Q: NDArray | None = None) -> tuple[NDArray, NDArray]:
        """
        Predict step: propagate state and covariance forward one timestep.

        Optionally override F / Q for time-varying systems.

        Returns
        -------
        x_pred : NDArray  predicted state
        P_pred : NDArray  predicted covariance
        """
        F = self.F if F is None else np.asarray(F, dtype=float)
        Q = self.Q if Q is None else np.asarray(Q, dtype=float)

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return self.x.copy(), self.P.copy()

    def update(
        self,
        z: NDArray,
        H: NDArray | None = None,
        R: NDArray | None = None,
    ) -> tuple[NDArray, NDArray]:
        """
        Update step: incorporate measurement *z*.

        Parameters
        ----------
        z : measurement vector  (m,)
        H : override measurement matrix (for EKF linearisation hooks)
        R : override measurement noise covariance

        Returns
        -------
        x_upd : NDArray  updated state
        P_upd : NDArray  updated covariance
        """
        H = self.H if H is None else np.asarray(H, dtype=float)
        R = self.R if R is None else np.asarray(R, dtype=float)
        z = np.asarray(z, dtype=float)

        S = H @ self.P @ H.T + R                    # innovation covariance
        K = self.P @ H.T @ np.linalg.inv(S)         # Kalman gain
        y = z - H @ self.x                           # innovation
        self.x = self.x + K @ y
        I = np.eye(self.P.shape[0])
        self.P = (I - K @ H) @ self.P               # Joseph form could be used for stability
        return self.x.copy(), self.P.copy()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def set_state(self, x: NDArray, P: NDArray) -> None:
        """Directly overwrite state and covariance (e.g. reinitialise)."""
        self.x = np.asarray(x, dtype=float).copy()
        self.P = np.asarray(P, dtype=float).copy()

    def __repr__(self) -> str:
        return (
            f"LinearKalmanFilter(n={self.F.shape[0]}, "
            f"m={self.H.shape[0]}, "
            f"x={self.x})"
        )
