"""
tests/test_coordinates.py

Radar range/azimuth → world (x,y) → back to range/azimuth roundtrip.
No cv2 dependency.
"""

from __future__ import annotations

import math
import pytest
import numpy as np


# ---------------------------------------------------------------------------
# Helpers (inlined so the test is self-contained)
# ---------------------------------------------------------------------------

def polar_to_cartesian(range_m: float, azimuth_deg: float):
    az = math.radians(azimuth_deg)
    return range_m * math.cos(az), range_m * math.sin(az)


def cartesian_to_polar(x: float, y: float):
    r   = math.sqrt(x**2 + y**2)
    az  = math.degrees(math.atan2(y, x))
    return r, az


def world_to_image(
    wx: float, wy: float,
    fx: float = 500.0, fy: float = 500.0,
    cx: float = 320.0, cy: float = 240.0,
    camera_height: float = 1.5,   # metres above road
    pitch_deg: float = -5.0,       # negative = camera tilted downward
) -> tuple:
    """Pinhole projection of a road-level point (no distortion).

    Axes: ``wx`` = lateral offset (positive = right of the camera),
    ``wy`` = forward distance along the road.  The camera sits
    ``camera_height`` above the road and is pitched down by ``-pitch_deg``.
    """
    down = -math.radians(pitch_deg)           # downward tilt, radians
    zc = wy * math.cos(down) + camera_height * math.sin(down)   # depth along optical axis
    yc = -wy * math.sin(down) + camera_height * math.cos(down)  # image-down offset
    xc = wx

    if zc <= 0.0:
        return None  # behind camera
    u = fx * xc / zc + cx
    v = fy * yc / zc + cy
    return u, v


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestPolarCartesianRoundtrip:
    """Polar ↔ Cartesian conversion."""

    @pytest.mark.parametrize("r, az", [
        (20.0,   0.0),
        (30.0,  45.0),
        (15.0, -30.0),
        (50.0,  90.0),
        (10.0, -90.0),
    ])
    def test_roundtrip(self, r, az):
        x, y = polar_to_cartesian(r, az)
        r2, az2 = cartesian_to_polar(x, y)
        assert abs(r2 - r) < 1e-9, f"Range mismatch: {r2} vs {r}"
        # Normalise azimuth difference
        diff = (az2 - az + 180) % 360 - 180
        assert abs(diff) < 1e-7, f"Azimuth mismatch: {az2} vs {az}"

    def test_origin_returns_zero_range(self):
        r, _ = cartesian_to_polar(0.0, 0.0)
        assert r == pytest.approx(0.0)

    def test_positive_x_axis(self):
        x, y = polar_to_cartesian(10.0, 0.0)
        assert x == pytest.approx(10.0, abs=1e-9)
        assert y == pytest.approx(0.0,  abs=1e-9)

    def test_positive_y_axis(self):
        x, y = polar_to_cartesian(10.0, 90.0)
        assert x == pytest.approx(0.0,  abs=1e-6)
        assert y == pytest.approx(10.0, abs=1e-6)


class TestWorldToImage:
    """World plane → image pixel projection sanity checks."""

    def test_centre_projects_near_principal_point(self):
        # Object directly in front, at road level
        uv = world_to_image(0.0, 20.0)
        assert uv is not None
        u, v = uv
        # Should be horizontally centred
        assert abs(u - 320.0) < 50.0

    def test_left_object_projects_left(self):
        uv_centre = world_to_image(0.0, 20.0)
        uv_left   = world_to_image(-5.0, 20.0)
        assert uv_centre is not None and uv_left is not None
        assert uv_left[0] < uv_centre[0], "Left object should project to smaller u"

    def test_closer_object_projects_lower(self):
        """In the pinhole model a closer (smaller wy) road object is lower (larger v)."""
        uv_far  = world_to_image(0.0, 30.0)
        uv_near = world_to_image(0.0, 10.0)
        assert uv_far is not None and uv_near is not None
        assert uv_near[1] > uv_far[1], "Closer object should have larger v (lower in image)"

    def test_object_behind_camera_returns_none(self):
        # wy = -5 is behind the camera
        result = world_to_image(0.0, -5.0)
        assert result is None


class TestRadarToWorldToCamera:
    """Full chain: radar polar → world Cartesian → image pixel."""

    @pytest.mark.parametrize("r, az", [(25.0, 10.0), (40.0, -20.0), (15.0, 5.0)])
    def test_full_chain_produces_valid_pixel(self, r, az):
        x_fwd, y_left = polar_to_cartesian(r, az)
        # radar/world frame is (forward, left); the camera helper wants (right, forward)
        uv = world_to_image(-y_left, x_fwd)
        # For reasonable forward-facing scenarios the pixel should be valid
        assert uv is not None, f"Projection returned None for r={r}, az={az}"
        u, v = uv
        # Pixel should be in a plausible range for a 640×480 image
        assert -500 < u < 1000
        assert -500 < v < 1000

    def test_range_and_azimuth_preserved_after_roundtrip(self):
        r_orig, az_orig = 30.0, 15.0
        wx, wy = polar_to_cartesian(r_orig, az_orig)
        r_back, az_back = cartesian_to_polar(wx, wy)
        assert r_back  == pytest.approx(r_orig,  abs=1e-8)
        assert az_back == pytest.approx(az_orig, abs=1e-6)
