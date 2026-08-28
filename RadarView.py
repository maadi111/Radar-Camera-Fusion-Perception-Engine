"""
visualization/radar_view.py

Top-down bird's-eye radar scatter plot rendered to a numpy image
(no matplotlib dependency – drawn with OpenCV primitives).
"""

from __future__ import annotations

import math
from typing import Sequence

import cv2
import numpy as np
from numpy.typing import NDArray


def draw_radar_view(
    detections: Sequence,
    width: int = 400,
    height: int = 400,
    max_range: float = 80.0,
    fov_deg: float = 120.0,
) -> NDArray:
    """
    Render a top-down radar bird's-eye view.

    Parameters
    ----------
    detections : list of RadarDetection (range, azimuth_deg, radial_velocity, snr)
    width, height : output image size in pixels
    max_range  : maximum range to display (metres)
    fov_deg    : total azimuth field of view (degrees)

    Returns
    -------
    BGR uint8 image of shape (height, width, 3)
    """
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:] = (15, 20, 15)  # dark green background

    cx = width // 2
    cy = height - 20         # sensor at bottom-centre
    scale = (height - 40) / max_range  # pixels per metre

    # Draw range rings
    for r in np.arange(20, max_range + 1, 20):
        radius_px = int(r * scale)
        cv2.circle(img, (cx, cy), radius_px, (40, 80, 40), 1)
        cv2.putText(
            img, f"{int(r)}m",
            (cx + 4, cy - radius_px + 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (60, 120, 60), 1,
        )

    # Draw azimuth boundary lines
    half_fov = math.radians(fov_deg / 2.0)
    for sign in (-1, 1):
        ex = cx + int(math.sin(sign * half_fov) * (height - 40))
        ey = cy - int(math.cos(sign * half_fov) * (height - 40))
        cv2.line(img, (cx, cy), (ex, ey), (50, 100, 50), 1)

    # Draw detections
    for det in detections:
        r   = float(getattr(det, "range", 0.0))
        az  = float(getattr(det, "azimuth_deg", 0.0))
        rv  = float(getattr(det, "radial_velocity", 0.0))
        snr = float(getattr(det, "snr", 10.0))

        if r > max_range:
            continue

        az_rad = math.radians(az)
        px = cx + int(r * scale * math.sin(az_rad))
        py = cy - int(r * scale * math.cos(az_rad))

        # Colour encodes radial velocity: approaching=red, receding=cyan
        intensity = min(255, int(abs(rv) / 30.0 * 255))
        colour = (0, 255 - intensity, intensity) if rv < 0 else (intensity, 255 - intensity, 0)

        dot_r = max(3, min(8, int(snr / 5)))
        cv2.circle(img, (px, py), dot_r, colour, -1)

        # Velocity arrow
        arrow_len = int(rv * 0.5 * scale)
        cv2.arrowedLine(
            img,
            (px, py),
            (px, py - arrow_len),
            (200, 200, 255), 1, tipLength=0.3,
        )

    # Label
    cv2.putText(
        img, "RADAR (top-down)",
        (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (100, 200, 100), 1,
    )
    # Sensor origin dot
    cv2.circle(img, (cx, cy), 5, (0, 255, 200), -1)

    return img
