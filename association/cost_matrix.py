"""
association/cost_matrix.py
===========================
Cost matrix builder for data association.

Supported cost functions:
    1. Euclidean distance       — simple geometric distance in world frame
    2. Mahalanobis distance     — uses predicted EKF covariance
    3. Combined                 — weighted combination of both

The cost matrix is passed to the Hungarian solver in ``hungarian.py``.
Gated-out pairs receive a large sentinel cost (INF_COST) to prevent assignment.
"""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

INF_COST: float = 1e9  # Sentinel for gated-out pairs


class CostMatrixBuilder:
    """Builds the cost matrix for Hungarian assignment.

    Parameters
    ----------
    mahalanobis_weight : float  Weight for Mahalanobis cost term
    euclidean_weight   : float  Weight for Euclidean cost term
    gate_threshold     : float  Chi-squared gate threshold
    max_distance_m     : float  Maximum Euclidean distance to consider
    """

    def __init__(
        self,
        mahalanobis_weight: float = 0.7,
        euclidean_weight: float = 0.3,
        gate_threshold: float = 9.210,
        max_distance_m: float = 8.0,
    ) -> None:
        self._maha_w = mahalanobis_weight
        self._euclid_w = euclidean_weight
        self._gate_thresh = gate_threshold
        self._max_dist = max_distance_m

    # ------------------------------------------------------------------
    def build(
        self,
        track_positions: List[np.ndarray],
        detection_positions: List[np.ndarray],
        predicted_covariances: Optional[List[np.ndarray]] = None,
        gate_matrix: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Build (n_tracks × n_detections) cost matrix.

        Parameters
        ----------
        track_positions       : list of (2,) position arrays [x, y]
        detection_positions   : list of (2,) position arrays [x, y]
        predicted_covariances : optional list of (2,2) position covariances
        gate_matrix           : optional bool array; False → assign INF_COST

        Returns
        -------
        cost : (n_tracks, n_detections) float64 array
        """
        track_positions = [np.asarray(p, dtype=np.float64) for p in track_positions]
        detection_positions = [np.asarray(p, dtype=np.float64) for p in detection_positions]
        n_t = len(track_positions)
        n_d = len(detection_positions)

        if n_t == 0 or n_d == 0:
            return np.zeros((n_t, n_d), dtype=np.float64)

        cost = np.full((n_t, n_d), INF_COST, dtype=np.float64)

        for i, tp in enumerate(track_positions):
            P_pos = predicted_covariances[i] if predicted_covariances is not None else None

            for j, dp in enumerate(detection_positions):
                # Check gate matrix first
                if gate_matrix is not None and not gate_matrix[i, j]:
                    continue

                # Euclidean distance cost
                diff = tp - dp
                euclid = float(np.linalg.norm(diff))
                if euclid > self._max_dist:
                    continue

                # Mahalanobis distance cost
                if P_pos is not None and self._maha_w > 0.0:
                    maha = self._mahalanobis(diff, P_pos)
                    cost[i, j] = (
                        self._maha_w * maha
                        + self._euclid_w * euclid
                    )
                else:
                    cost[i, j] = euclid

        return cost

    # ------------------------------------------------------------------
    def _mahalanobis(
        self,
        diff: np.ndarray,
        P: np.ndarray,
    ) -> float:
        """Compute Mahalanobis distance: sqrt(diffᵀ P⁻¹ diff)."""
        try:
            P_inv = np.linalg.inv(P + np.eye(len(P)) * 1e-9)
            d_sq = float(diff @ P_inv @ diff)
            return math.sqrt(max(0.0, d_sq))
        except np.linalg.LinAlgError:
            return float(np.linalg.norm(diff))

    # ------------------------------------------------------------------
    def velocity_cost(
        self,
        track_velocities: List[np.ndarray],
        detection_radial_velocities: List[float],
        track_positions: List[np.ndarray],
        detection_positions: List[np.ndarray],
    ) -> np.ndarray:
        """Optional: additional velocity consistency cost.

        For each (track, detection) pair, compute the expected radial velocity
        from the track velocity and compare with the measured radar radial velocity.
        Returns a (n_tracks, n_detections) additive cost array.
        """
        n_t = len(track_velocities)
        n_d = len(detection_radial_velocities)
        v_cost = np.zeros((n_t, n_d), dtype=np.float64)

        for i, (tv, tp) in enumerate(zip(track_velocities, track_positions)):
            for j, (rv, dp) in enumerate(zip(detection_radial_velocities, detection_positions)):
                # Unit vector from ego to detection
                diff = dp - tp
                dist = float(np.linalg.norm(diff)) + 1e-9
                unit = diff / dist
                # Expected radial velocity (track velocity projected onto range direction)
                expected_rv = float(np.dot(tv[:2], unit[:2]))
                v_cost[i, j] = abs(expected_rv - rv)

        return v_cost


# standalone import fix
import math
