"""
perception/camera/detector.py
==============================
YOLO-based camera object detector with graceful fallback to a
SyntheticDetector for demo / unit-testing without hardware or model files.

Usage
-----
detector = CameraDetector(config)
detections = detector.detect(frame, timestamp)

Each returned Detection carries a stable bbox and metadata;
downstream tracking assigns persistent track_ids.
"""

from __future__ import annotations

import logging
import math
import random
import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Core data model
# ---------------------------------------------------------------------------

@dataclass
class Detection:
    """Single object detection from the camera pipeline.

    Attributes
    ----------
    timestamp   : float  UNIX seconds
    track_id    : int    -1 until assigned by tracker
    class_id    : int    COCO class index
    class_name  : str    human-readable class label
    confidence  : float  [0, 1]
    bbox        : Tuple  (x1, y1, x2, y2) in pixels
    bbox_center : Tuple  (cx, cy) in pixels
    bbox_bottom_center : Tuple  (bx, by) foot-point in pixels
    depth_estimate : Optional[float]  metres, from bbox-height heuristic
    """

    timestamp: float
    track_id: int
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[float, float, float, float]          # (x1, y1, x2, y2)
    bbox_center: Tuple[float, float] = field(init=False)
    bbox_bottom_center: Tuple[float, float] = field(init=False)
    depth_estimate: Optional[float] = None

    def __post_init__(self) -> None:
        x1, y1, x2, y2 = self.bbox
        self.bbox_center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
        self.bbox_bottom_center = ((x1 + x2) / 2.0, float(y2))

    @property
    def width(self) -> float:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> float:
        return self.bbox[3] - self.bbox[1]

    @property
    def area(self) -> float:
        return self.width * self.height

    def estimate_depth(
        self,
        fy: float,
        reference_height_m: float = 1.6,
    ) -> float:
        """Estimate metric depth from bounding-box height and focal length.

        Z ≈ fy * H_real / H_pixels

        Parameters
        ----------
        fy                : float  focal length in pixels (vertical)
        reference_height_m: float  assumed real-world object height
        """
        if self.height < 1.0:
            return float("inf")
        depth = (fy * reference_height_m) / self.height
        self.depth_estimate = depth
        return depth


# ---------------------------------------------------------------------------
# COCO label map (subset)
# ---------------------------------------------------------------------------

COCO_NAMES: dict[int, str] = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


# ---------------------------------------------------------------------------
# Synthetic detector — pure Python, no ML dependencies
# ---------------------------------------------------------------------------

class SyntheticDetector:
    """Generates plausible synthetic detections for demo/testing.

    Simulates vehicles approaching the camera from various azimuths.
    Each "vehicle" follows a simple constant-velocity trajectory.
    """

    def __init__(
        self,
        image_width: int = 1280,
        image_height: int = 720,
        num_vehicles: int = 3,
        seed: int = 42,
        fy: float = 800.0,
        reference_height_m: float = 1.6,
    ) -> None:
        self.image_width = image_width
        self.image_height = image_height
        self.fy = fy
        self.reference_height_m = reference_height_m

        rng = random.Random(seed)
        self._vehicles: List[dict] = []
        for i in range(num_vehicles):
            # Start vehicles at different lateral positions and depths
            cx0 = rng.uniform(0.2, 0.8) * image_width
            depth0 = rng.uniform(30.0, 60.0)    # metres
            vz = rng.uniform(-8.0, -4.0)          # approaching (negative Z = closer)
            vx = rng.uniform(-1.0, 1.0)           # slight lateral drift in m/s
            self._vehicles.append(
                {
                    "id": i,
                    "cx": cx0,        # image-plane centre x
                    "depth": depth0,  # metric depth
                    "vz": vz,         # depth change rate (m/s)
                    "vx": vx,         # lateral change rate (m/s per second; scaled to pixels)
                    "class_id": rng.choice([2, 7]),  # car or truck
                }
            )
        self._t0: Optional[float] = None

    def detect(
        self,
        frame: Optional[np.ndarray],
        timestamp: float,
    ) -> List[Detection]:
        """Return synthetic detections for the given timestamp."""
        if self._t0 is None:
            self._t0 = timestamp
        dt = timestamp - self._t0

        detections: List[Detection] = []
        for v in self._vehicles:
            depth = v["depth"] + v["vz"] * dt
            if depth <= 1.0:
                depth = 1.0

            # bbox height from depth
            h_px = (self.fy * self.reference_height_m) / depth
            w_px = h_px * 0.7                       # approx aspect ratio

            cx = v["cx"] + v["vx"] * dt * 20.0      # pixel lateral drift
            cy_bottom = (self.image_height / 2.0) + (self.image_height * 0.4) * (
                1.0 - depth / 60.0
            )
            cy = cy_bottom - h_px / 2.0

            x1 = max(0.0, cx - w_px / 2.0)
            y1 = max(0.0, cy - h_px / 2.0)
            x2 = min(float(self.image_width), cx + w_px / 2.0)
            y2 = min(float(self.image_height), cy + h_px / 2.0)

            if x2 <= x1 or y2 <= y1:
                continue

            det = Detection(
                timestamp=timestamp,
                track_id=-1,
                class_id=v["class_id"],
                class_name=COCO_NAMES.get(v["class_id"], "unknown"),
                confidence=random.uniform(0.72, 0.97),
                bbox=(x1, y1, x2, y2),
                depth_estimate=depth,
            )
            detections.append(det)

        return detections


# ---------------------------------------------------------------------------
# Main detector — wraps ultralytics with fallback
# ---------------------------------------------------------------------------

class CameraDetector:
    """Object detector wrapping Ultralytics YOLO with synthetic fallback.

    Configuration keys (from camera.yaml / dict):
        use_synthetic         bool
        intrinsics.fy         float
        detector.model        str
        detector.confidence_threshold  float
        detector.target_classes list[int]
        image_width / image_height  int
    """

    def __init__(self, config: dict) -> None:
        self._config = config
        self._use_synthetic: bool = config.get("use_synthetic", True)
        self._target_classes: List[int] = config.get("detector", {}).get(
            "target_classes", [0, 2, 5, 7]
        )
        self._conf_thresh: float = config.get("detector", {}).get(
            "confidence_threshold", 0.45
        )
        intrinsics = config.get("intrinsics", {})
        self._fy: float = float(intrinsics.get("fy", 800.0))
        self._image_width: int = int(config.get("image_width", 1280))
        self._image_height: int = int(config.get("image_height", 720))

        self._yolo_model = None
        self._synthetic = SyntheticDetector(
            image_width=self._image_width,
            image_height=self._image_height,
            num_vehicles=config.get("synthetic", {}).get("num_vehicles", 3),
            fy=self._fy,
        )

        if not self._use_synthetic:
            self._try_load_yolo(config.get("detector", {}).get("model", "yolov8n.pt"))

    # ------------------------------------------------------------------
    def _try_load_yolo(self, model_path: str) -> None:
        try:
            from ultralytics import YOLO  # type: ignore

            self._yolo_model = YOLO(model_path)
            logger.info("Loaded YOLO model: %s", model_path)
        except ImportError:
            logger.warning(
                "ultralytics not installed — falling back to SyntheticDetector."
            )
            self._use_synthetic = True
        except Exception as exc:
            logger.warning("Failed to load YOLO model (%s) — fallback. %s", model_path, exc)
            self._use_synthetic = True

    # ------------------------------------------------------------------
    def detect(
        self,
        frame: Optional[np.ndarray],
        timestamp: Optional[float] = None,
    ) -> List[Detection]:
        """Run detection on *frame* and return a list of Detection objects.

        Parameters
        ----------
        frame     : H×W×3 BGR numpy array, or None (synthetic mode)
        timestamp : UNIX seconds; defaults to time.time()
        """
        if timestamp is None:
            timestamp = time.time()

        if self._use_synthetic or self._yolo_model is None:
            return self._synthetic.detect(frame, timestamp)

        return self._run_yolo(frame, timestamp)

    # ------------------------------------------------------------------
    def _run_yolo(self, frame: np.ndarray, timestamp: float) -> List[Detection]:
        results = self._yolo_model(frame, verbose=False)[0]
        detections: List[Detection] = []

        for box in results.boxes:
            cls_id = int(box.cls.item())
            if cls_id not in self._target_classes:
                continue
            conf = float(box.conf.item())
            if conf < self._conf_thresh:
                continue
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0].tolist())
            det = Detection(
                timestamp=timestamp,
                track_id=-1,
                class_id=cls_id,
                class_name=COCO_NAMES.get(cls_id, "unknown"),
                confidence=conf,
                bbox=(x1, y1, x2, y2),
            )
            det.estimate_depth(self._fy)
            detections.append(det)

        return detections
