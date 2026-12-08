"""
tests/test_association.py

Verifies that the Hungarian matcher produces correct C→R assignments for
a known spatial layout and that Mahalanobis distance orders correctly
vs. Euclidean distance.
"""

from __future__ import annotations

import math
import numpy as np
import pytest

from association.cost_matrix import CostMatrixBuilder
from association.hungarian import HungarianAssociation


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

# Camera tracks (world positions, metres)
CAM_POSITIONS = [
    (10.0, 20.0),   # C0
    (25.0, 20.0),   # C1
    (40.0, 15.0),   # C2
]

# Radar detections (world positions, metres) – intentionally shuffled order
RAD_POSITIONS = [
    (40.5, 14.8),   # R0 ↔ C2
    (10.3, 20.2),   # R1 ↔ C0
    (25.1, 19.7),   # R2 ↔ C1
]

# Expected assignment: camera_idx → radar_idx
EXPECTED = {0: 1, 1: 2, 2: 0}


# ---------------------------------------------------------------------------
# Tests: Hungarian assignment
# ---------------------------------------------------------------------------

class TestHungarianAssignment:
    """Hungarian matcher produces the correct C→R mapping."""

    def test_correct_assignment(self):
        builder = CostMatrixBuilder()
        matcher = HungarianAssociation()

        cost = builder.build(CAM_POSITIONS, RAD_POSITIONS)
        row_ind, col_ind = matcher.assign(cost)

        assignment = dict(zip(row_ind, col_ind))
        for ci, ri in EXPECTED.items():
            assert assignment.get(ci) == ri, (
                f"Expected C{ci}→R{ri} but got C{ci}→R{assignment.get(ci)}"
            )

    def test_empty_camera_list(self):
        builder = CostMatrixBuilder()
        matcher = HungarianAssociation()
        cost = builder.build([], RAD_POSITIONS)
        row_ind, col_ind = matcher.assign(cost)
        assert len(row_ind) == 0

    def test_empty_radar_list(self):
        builder = CostMatrixBuilder()
        matcher = HungarianAssociation()
        cost = builder.build(CAM_POSITIONS, [])
        row_ind, col_ind = matcher.assign(cost)
        assert len(row_ind) == 0

    def test_single_object(self):
        builder = CostMatrixBuilder()
        matcher = HungarianAssociation()
        cost = builder.build([(5.0, 10.0)], [(5.2, 9.8)])
        row_ind, col_ind = matcher.assign(cost)
        assert list(row_ind) == [0]
        assert list(col_ind) == [0]

    def test_assignment_is_injective(self):
        """Each radar detection is assigned at most once."""
        builder = CostMatrixBuilder()
        matcher = HungarianAssociation()
        cost = builder.build(CAM_POSITIONS, RAD_POSITIONS)
        _, col_ind = matcher.assign(cost)
        assert len(col_ind) == len(set(col_ind)), "Radar detections assigned more than once"


# ---------------------------------------------------------------------------
# Tests: Cost matrix & Mahalanobis vs. Euclidean ordering
# ---------------------------------------------------------------------------

class TestCostMatrix:
    """Cost matrix reflects spatial distances correctly."""

    def test_diagonal_is_minimum_per_row(self):
        """
        When camera and radar positions are perfectly aligned in order,
        the minimum cost in each row should be on the diagonal.
        """
        positions = [(i * 15.0, 20.0) for i in range(4)]
        noisy     = [(i * 15.0 + 0.1, 20.1) for i in range(4)]

        builder = CostMatrixBuilder()
        cost = builder.build(positions, noisy)
        for i in range(cost.shape[0]):
            assert np.argmin(cost[i]) == i, (
                f"Row {i}: minimum not on diagonal (got {np.argmin(cost[i])})"
            )

    def test_mahalanobis_vs_euclidean_ordering(self):
        """
        With an elongated uncertainty covariance, Mahalanobis distance
        orders two points differently from Euclidean distance.

        Query q = (0, 0); A = (2, 0) lies along the high-variance axis,
        B = (0, 1) along the low-variance axis; P = diag(4, 0.25).

        Euclidean:   d(q,A) = 2 > d(q,B) = 1   -> B is closer
        Mahalanobis: d(q,A) = 1 < d(q,B) = 2   -> A is closer
        """
        q = [(0.0, 0.0)]
        dets = [(2.0, 0.0), (0.0, 1.0)]  # A, B
        P = [np.diag([4.0, 0.25])]

        euclid_only = CostMatrixBuilder(mahalanobis_weight=0.0, euclidean_weight=1.0)
        maha_only = CostMatrixBuilder(mahalanobis_weight=1.0, euclidean_weight=0.0)

        c_euclid = euclid_only.build(q, dets)
        c_maha = maha_only.build(q, dets, predicted_covariances=P)

        assert int(np.argmin(c_euclid[0])) == 1, "Euclidean should prefer B"
        assert int(np.argmin(c_maha[0])) == 0, "Mahalanobis should prefer A"
        assert c_maha[0, 0] == pytest.approx(1.0, abs=1e-6)
        assert c_maha[0, 1] == pytest.approx(2.0, abs=1e-6)
