"""
association/gating.py
======================
Spatial gating for data association.

Purpose: Quickly reject obviously incompatible camera-track / radar-detection
pairs before computing the expensive Mahalanobis cost matrix.

Two gate types:
    1. Euclidean distance gate — simple, fast, uses metric world positions
    2. Ellipsoid gate          — Mahalanobis distance gate using predicted
                                 covariance from the EKF

A pair passes gating if it passes at least one configured gate.
"""

from __future__ import annotations

import logging
import math
from typing import List, Optional, Tuple

import numpy as np
from scipy.stats import chi2

logger = logging.getLogger(__name__)


def ellipsoid_gate(
    innovation: np.ndarray,
    S: np.ndarray,
    gate_threshold: float = 9.210,
) -> bool:
    """Test whether an innovation vector falls within the ellipsoidal gate.

    Gate criterion (chi-squared gating):
        d² = νᵀ S⁻¹ ν ≤ χ²_{α, dof}

    where:
        ν     = innovation (measurement - prediction)
        S     = innovation covariance  H P Hᵀ + R
        gate  = chi-squared threshold (default 9.210 = 95% for dof=2)

    Parameters
    ----------
    innovation      : (n,) measurement innovation vector
    S               : (n, n) innovation covariance matrix
    gate_threshold  : chi-squared threshold

    Returns
    -------
    True if inside gate, False if outside
    """
    try:
        S_inv = np.linalg.inv(S)
    except np.linalg.LinAlgError:
        logger.warning("Singular innovation covariance — gate rejected.")
        return False

    d_sq = float(innovation @ S_inv @ innovation)
    return d_sq <= gate_threshold


class SpatialGate:
    """Spatial gating filter for (track, detection) pairs.

    Parameters
    ----------
    max_distance_m  : float  Euclidean distance threshold (metres)
    gate_threshold  : float  Chi-squared gate threshold (Mahalanobis)
    use_mahalanobis : bool   If True and covariance available, use Mahalanobis
    """

    def __init__(
        self,
        max_distance_m: float = 8.0,
        gate_threshold: float = 9.210,
        use_mahalanobis: bool = True,
    ) -> None:
        self._max_dist = max_distance_m
        self._gate_thresh = gate_threshold
        self._use_maha = use_mahalanobis

    # ------------------------------------------------------------------
    def passes_euclidean(
        self,
        track_pos: np.ndarray,
        detection_pos: np.ndarray,
    ) -> bool:
        """Check simple Euclidean distance gate."""
        d = float(np.linalg.norm(track_pos - detection_pos))
        return d <= self._max_dist

    # ------------------------------------------------------------------
    def passes_mahalanobis(
        self,
        innovation: np.ndarray,
        S: np.ndarray,
    ) -> bool:
        """Check ellipsoidal (Mahalanobis) gate."""
        return ellipsoid_gate(innovation, S, self._gate_thresh)

    # ------------------------------------------------------------------
    def gate(
        self,
        track_pos: np.ndarray,
        detection_pos: np.ndarray,
        innovation: Optional[np.ndarray] = None,
        S: Optional[np.ndarray] = None,
    ) -> bool:
        """Combined gate: euclidean AND optionally Mahalanobis.

        Returns True if pair passes all active gates.
        """
        if not self.passes_euclidean(track_pos, detection_pos):
            return False
        if self._use_maha and innovation is not None and S is not None:
            if not self.passes_mahalanobis(innovation, S):
                return False
        return True

    # ------------------------------------------------------------------
    def build_gate_matrix(
        self,
        track_positions: List[np.ndarray],
        detection_positions: List[np.ndarray],
        innovations: Optional[List[np.ndarray]] = None,
        covariances: Optional[List[np.ndarray]] = None,
    ) -> np.ndarray:
        """Build binary gate matrix: gate_mat[i, j] = True if pair (i,j) passes.

        Parameters
        ----------
        track_positions     : list of (2,) or (3,) arrays
        detection_positions : list of (2,) or (3,) arrays
        innovations         : optional list of innovation vectors (one per track)
        covariances         : optional list of innovation covariance matrices

        Returns
        -------
        gate_matrix : (n_tracks, n_detections) bool array
        """
        n_t = len(track_positions)
        n_d = len(detection_positions)
        gate_mat = np.zeros((n_t, n_d), dtype=bool)

        for i, tp in enumerate(track_positions):
            innov_i = innovations[i] if innovations else None
            S_i = covariances[i] if covariances else None

            for j, dp in enumerate(detection_positions):
                innov_ij = innov_i  # same track prediction vs each detection
                gate_mat[i, j] = self.gate(tp, dp, innov_ij, S_i)

        return gate_mat
