"""
association/hungarian.py
=========================
Hungarian (Jonker-Volgenant / scipy) global assignment solver.

Wraps ``scipy.optimize.linear_sum_assignment`` to:
    1. Filter cost matrix by a maximum-cost threshold.
    2. Return structured AssociationResult with matched and unmatched sets.

Usage
-----
solver = HungarianAssociation(max_cost=INF_COST * 0.5)
result = solver.solve(cost_matrix)
# result.matched_pairs   : List[(track_idx, detection_idx)]
# result.unmatched_tracks: List[track_idx]
# result.unmatched_dets  : List[detection_idx]
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from association.cost_matrix import INF_COST

logger = logging.getLogger(__name__)


@dataclass
class AssociationResult:
    """Result of the Hungarian assignment.

    Attributes
    ----------
    matched_pairs     : list of (track_idx, detection_idx) tuples
    unmatched_tracks  : list of track indices with no assigned detection
    unmatched_dets    : list of detection indices with no assigned track
    total_cost        : sum of matched pair costs
    """

    matched_pairs: List[Tuple[int, int]] = field(default_factory=list)
    unmatched_tracks: List[int] = field(default_factory=list)
    unmatched_dets: List[int] = field(default_factory=list)
    total_cost: float = 0.0


class HungarianAssociation:
    """Global assignment via Hungarian algorithm.

    Parameters
    ----------
    max_cost : float  Pairs with cost above this threshold are rejected
                      (treated as unmatched even if assigned).
    """

    def __init__(self, max_cost: float = 5.0) -> None:
        self._max_cost = max_cost

    # ------------------------------------------------------------------
    def solve(self, cost_matrix: np.ndarray) -> AssociationResult:
        """Solve the assignment problem.

        Parameters
        ----------
        cost_matrix : (n_tracks, n_detections) float64 array
                      Use INF_COST for gated-out pairs.

        Returns
        -------
        AssociationResult
        """
        n_t, n_d = cost_matrix.shape
        result = AssociationResult()

        if n_t == 0 and n_d == 0:
            return result

        if n_t == 0:
            result.unmatched_dets = list(range(n_d))
            return result

        if n_d == 0:
            result.unmatched_tracks = list(range(n_t))
            return result

        # scipy Hungarian — returns (row_ind, col_ind)
        row_ind, col_ind = linear_sum_assignment(cost_matrix)

        matched_tracks: set = set()
        matched_dets: set = set()

        for r, c in zip(row_ind, col_ind):
            cost = cost_matrix[r, c]
            if cost < self._max_cost:
                result.matched_pairs.append((int(r), int(c)))
                result.total_cost += float(cost)
                matched_tracks.add(int(r))
                matched_dets.add(int(c))
            else:
                logger.debug("pair (%d, %d) rejected: cost %.3f >= %.3f", r, c, cost, self._max_cost)

        result.unmatched_tracks = [i for i in range(n_t) if i not in matched_tracks]
        result.unmatched_dets = [j for j in range(n_d) if j not in matched_dets]
        return result

    # ------------------------------------------------------------------
    def assign(self, cost_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Convenience wrapper returning only the accepted (rows, cols) index arrays.

        Pairs gated out (INF_COST) or above ``max_cost`` are dropped, so both
        arrays are empty when the matrix is empty or fully gated.
        """
        result = self.solve(cost_matrix)
        if not result.matched_pairs:
            return np.empty(0, dtype=int), np.empty(0, dtype=int)
        rows, cols = zip(*result.matched_pairs)
        return np.asarray(rows, dtype=int), np.asarray(cols, dtype=int)
