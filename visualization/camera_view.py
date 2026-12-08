"""
visualization/camera_view.py

Draws bounding boxes, track IDs, distance labels, confidence scores, and
sensor-source tags on a camera frame.
"""

from __future__ import annotations

from typing import List, Optional, Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from fusion.ekf import SourceStatus
from fusion.fusion_engine import FusedObjectState


# Colour map per source status (BGR)
_SOURCE_COLOURS = {
    SourceStatus.CAMERA_ONLY:    (255, 180,  0),   # blue-ish
    SourceStatus.RADAR_ONLY:     (0,   200, 50),    # green
    SourceStatus.CAMERA_RADAR:   (0,   200, 255),   # gold
    SourceStatus.PREDICTION_ONLY:(128, 128, 128),   # grey
}

_CLASS_NAMES = {0: "CAR", 1: "PEDESTRIAN", 2: "CYCLIST", 3: "TRUCK"}


def draw_on_frame(
    frame: NDArray,
    detections: Sequence,
    fused_states: Optional[Sequence[FusedObjectState]] = None,
    scale: float = 1.0,
) -> NDArray:
    """
    Draw detection bounding boxes and fused-state overlays on *frame*.

    Parameters
    ----------
    frame       : HxWx3 uint8 BGR image (modified in-place; a copy is made)
    detections  : list of Detection objects from camera/detector.py
    fused_states: optional list of FusedObjectState for distance/source labels
    scale       : resize scale for text / line thickness

    Returns
    -------
    Annotated BGR frame (new array).
    """
    out = frame.copy()
    thickness = max(1, int(2 * scale))
    font_scale = 0.55 * scale

    # Build fused-state lookup by object_id ≡ track_id
    fused_by_id: dict = {}
    if fused_states:
        for fs in fused_states:
            fused_by_id[fs.object_id] = fs

    for det in detections:
        bbox = getattr(det, "bbox", None)
        if bbox is None:
            continue
        x1, y1, x2, y2 = [int(v) for v in bbox]
        tid = getattr(det, "track_id", 0)
        cls = getattr(det, "class_id", 0)
        conf = getattr(det, "confidence", 0.0)
        cls_name = _CLASS_NAMES.get(cls, "OBJ")

        # Pick colour from fused source if available
        fs = fused_by_id.get(tid)
        colour = _source_colour(fs)

        # Bounding box
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, thickness)

        # Header label: "CAR #3"
        label_top = f"{cls_name} #{tid}"
        _draw_label(out, label_top, (x1, y1 - 4), colour, font_scale, thickness)

        # Footer label: distance + conf + source
        dist_str = ""
        src_str = ""
        if fs is not None:
            dist_str = f"{fs.range:.1f}m"
            src_str = fs.source.name.replace("_", " ")
        conf_str = f"conf={conf:.2f}"
        label_bot = "  ".join(filter(None, [dist_str, conf_str, src_str]))
        _draw_label(out, label_bot, (x1, y2 + 14), colour, font_scale * 0.85, 1)

    return out


def _source_colour(fs: Optional[FusedObjectState]) -> tuple:
    if fs is None:
        return (200, 200, 200)
    return _SOURCE_COLOURS.get(fs.source, (200, 200, 200))


def _draw_label(
    img: NDArray,
    text: str,
    origin: tuple,
    colour: tuple,
    font_scale: float,
    thickness: int,
) -> None:
    """Draw a filled-background text label."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    x, y = origin
    # clamp to frame
    x = max(0, min(x, img.shape[1] - tw - 2))
    y = max(th + 2, y)

    # Background rectangle
    cv2.rectangle(img, (x - 1, y - th - 2), (x + tw + 1, y + baseline), (20, 20, 20), -1)
    cv2.putText(img, text, (x, y), font, font_scale, colour, thickness, cv2.LINE_AA)
