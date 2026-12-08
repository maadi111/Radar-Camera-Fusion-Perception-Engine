"""
visualization/fused_view.py

FusedViewer assembles a split-screen composite frame:
  ┌───────────────────────────────┐
  │      camera frame (top)       │
  ├──────────────┬────────────────┤
  │  radar BEV   │  fused world   │
  └──────────────┴────────────────┘

All panels are rendered with OpenCV primitives only.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
from numpy.typing import NDArray

from fusion.ekf import SourceStatus
from fusion.fusion_engine import FusedObjectState
from visualization.camera_view import draw_on_frame
from visualization.radar_view import draw_radar_view


# Colour per source (BGR)
_SRC_COL = {
    SourceStatus.CAMERA_ONLY:     (255, 160,  30),
    SourceStatus.RADAR_ONLY:      (50,  220,  50),
    SourceStatus.CAMERA_RADAR:    (0,   220, 255),
    SourceStatus.PREDICTION_ONLY: (120, 120, 120),
}


class FusedViewer:
    """
    Assembles a composite visualisation frame each timestep.

    Parameters
    ----------
    output_width  : total composite width (pixels)
    output_height : total composite height (pixels)
    world_range   : half-range of the world view (metres)
    """

    def __init__(
        self,
        output_width: int = 1280,
        output_height: int = 960,
        world_range: float = 60.0,
        max_radar_range: float = 80.0,
    ) -> None:
        self.output_width = output_width
        self.output_height = output_height
        self.world_range = world_range
        self.max_radar_range = max_radar_range

        # Layout
        self._cam_h = output_height * 2 // 3
        self._bot_h = output_height - self._cam_h
        self._half_w = output_width // 2

    def render(
        self,
        camera_frame: NDArray,
        camera_dets: Sequence,
        radar_dets: Sequence,
        fused_states: Sequence[FusedObjectState],
    ) -> NDArray:
        """
        Build one composite frame.

        Parameters
        ----------
        camera_frame : raw BGR camera image
        camera_dets  : list of Detection objects
        radar_dets   : list of RadarDetection objects
        fused_states : list of FusedObjectState

        Returns
        -------
        Composite BGR frame ready for cv2.VideoWriter.
        """
        composite = np.zeros((self.output_height, self.output_width, 3), dtype=np.uint8)

        # ---- Top panel: annotated camera frame ------------------------------
        cam_annotated = draw_on_frame(camera_frame, camera_dets, list(fused_states))
        cam_resized = cv2.resize(cam_annotated, (self.output_width, self._cam_h))
        composite[: self._cam_h, :] = cam_resized

        # ---- Bottom-left: radar BEV -----------------------------------------
        radar_img = draw_radar_view(
            radar_dets,
            width=self._half_w,
            height=self._bot_h,
            max_range=self.max_radar_range,
        )
        composite[self._cam_h :, : self._half_w] = radar_img

        # ---- Bottom-right: fused world view ---------------------------------
        world_img = self._draw_world_view(
            fused_states,
            width=self._half_w,
            height=self._bot_h,
        )
        composite[self._cam_h :, self._half_w :] = world_img

        # Divider lines
        cv2.line(composite, (0, self._cam_h), (self.output_width, self._cam_h), (60, 60, 60), 2)
        cv2.line(composite, (self._half_w, self._cam_h), (self._half_w, self.output_height), (60, 60, 60), 2)

        return composite

    def _draw_world_view(
        self,
        fused_states: Sequence[FusedObjectState],
        width: int,
        height: int,
    ) -> NDArray:
        """
        Top-down world coordinate view with trajectory polylines and
        heading arrows.
        """
        img = np.full((height, width, 3), (18, 18, 30), dtype=np.uint8)

        # Grid
        cx, cy = width // 2, height // 2
        scale = min(width, height) / (2.0 * self.world_range)

        for r in np.arange(10, self.world_range + 1, 10):
            pr = int(r * scale)
            cv2.circle(img, (cx, cy), pr, (40, 40, 70), 1)
        cv2.line(img, (cx, 0), (cx, height), (40, 40, 70), 1)
        cv2.line(img, (0, cy), (width, cy), (40, 40, 70), 1)

        for fs in fused_states:
            colour = _SRC_COL.get(fs.source, (180, 180, 180))
            px, py = _world_to_px(fs.position[0], fs.position[1], cx, cy, scale)

            # Trajectory polyline
            if len(fs.trajectory) > 1:
                pts = [
                    _world_to_px(tx, ty, cx, cy, scale)
                    for _, tx, ty in fs.trajectory[-40:]
                ]
                for i in range(1, len(pts)):
                    alpha = i / len(pts)
                    c = tuple(int(v * alpha) for v in colour)
                    cv2.line(img, pts[i - 1], pts[i], c, 1)

            # Object circle
            cv2.circle(img, (px, py), 7, colour, -1)

            # Heading arrow
            vx, vy = fs.velocity
            speed = math.sqrt(vx**2 + vy**2)
            if speed > 0.5:
                arrow_scale = min(30.0, speed * 3.0) * scale / self.world_range * 15
                ex = px + int(vx / speed * arrow_scale)
                ey = py - int(vy / speed * arrow_scale)  # y inverted
                cv2.arrowedLine(img, (px, py), (ex, ey), colour, 2, tipLength=0.4)

            # ID label
            cv2.putText(
                img,
                f"#{fs.object_id}",
                (px + 8, py - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                colour,
                1,
            )

        cv2.putText(
            img, "FUSED WORLD",
            (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 200), 1,
        )
        # Sensor origin
        cv2.circle(img, (cx, cy), 5, (0, 255, 200), -1)
        return img


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _world_to_px(
    wx: float, wy: float, cx: int, cy: int, scale: float
) -> Tuple[int, int]:
    """World coords (metres) → pixel coords (top-down, y-up world = y-down pixel)."""
    px = cx + int(wx * scale)
    py = cy - int(wy * scale)
    return px, py
