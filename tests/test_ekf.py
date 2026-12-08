"""EKF regression tests (radar innovation must use the nonlinear h(x))."""

from __future__ import annotations

import math

import numpy as np
import pytest

from fusion.ekf import ExtendedKalmanFilter


def _ekf(x, y):
    return ExtendedKalmanFilter(x0=np.array([x, y, 0.0, 0.0]), P0=np.diag([36.0, 36.0, 25.0, 25.0]))


@pytest.mark.parametrize("r, az_deg", [(30.0, 40.0), (25.0, -25.0), (45.0, 10.0), (15.0, 0.0)])
def test_radar_update_converges_off_boresight(r, az_deg):
    """Before the fix the predicted azimuth was always 0 deg, so off-axis targets drifted."""
    truth = np.array([r * math.cos(math.radians(az_deg)), r * math.sin(math.radians(az_deg))])
    ekf = _ekf(truth[0] - 6.0, truth[1] + 5.0)
    for _ in range(12):   # azimuth sigma is 1.5 deg, so lateral convergence is gradual
        ekf.update_radar(r, az_deg)
    assert np.linalg.norm(ekf.position - truth) < 0.5


def test_bearing_only_update_keeps_range():
    """A huge range variance must leave range untouched and only steer the bearing."""
    ekf = _ekf(30.0, 4.0)
    ekf.update_radar(30.4, 7.5)
    r_before = float(np.hypot(*ekf.position))
    sig = math.radians(0.3)
    ekf.update_radar(r_before, 12.0, R_override=np.diag([1e6, sig * sig]))
    r_after = float(np.hypot(*ekf.position))
    az_after = math.degrees(math.atan2(ekf.position[1], ekf.position[0]))
    assert abs(r_after - r_before) < 0.1
    assert abs(az_after - 12.0) < 1.0


def test_camera_update_pulls_toward_measurement():
    ekf = _ekf(10.0, 0.0)
    for _ in range(5):
        ekf.update_camera(14.0, 2.0)
    assert np.linalg.norm(ekf.position - np.array([14.0, 2.0])) < 0.5
