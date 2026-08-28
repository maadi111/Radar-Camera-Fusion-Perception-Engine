"""
perception/camera/tracker.py
=============================
ByteTrack-style multi-object tracker wrapping CameraDetector.

Implements the core ByteTrack ideas:
  - High-confidence detections matched first (greedy IoU).
  - Low-confidence detections used to re-associate lost tracks.
  - Unmatched tracks kept alive for `max_age` frames before deletion.

This is a self-contained implementation using only NumPy + scipy — no
external ByteTrack library required.

Usage
-----
tracker = CameraTracker(config)
tracks = tracker.update(frame, timestamp)
# Each returned Detection has a stable track_id >= 0.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from perception.camera.detector import CameraDetector, Detection

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# IoU helpers
# ---------------------------------------------------------------------------

def _iou(boxA: Tuple[float, ...], boxB: Tuple[float, ...]) -> float:
    """Intersection-over-Union for (x1,y1,x2,y2) boxes."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0.0, xB - xA) * max(0.0, yB - yA)
    if inter == 0.0:
        return 0.0
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / (areaA + areaB - inter + 1e-9)


def _iou_matrix(
    pred_boxes: List[Tuple[float, ...]],
    det_boxes: List[Tuple[float, ...]],
) -> np.ndarray:
    mat = np.zeros((len(pred_boxes), len(det_boxes)), dtype=np.float32)
    for i, pb in enumerate(pred_boxes):
        for j, db in enumerate(det_boxes):
            mat[i, j] = _iou(pb, db)
    return mat


# ---------------------------------------------------------------------------
# Internal track state
# ---------------------------------------------------------------------------

@dataclass
class _TrackState:
    track_id: int
    last_detection: Detection
    hits: int = 1
    misses: int = 0
    confirmed: bool = False

    def predict_bbox(self) -> Tuple[float, float, float, float]:
        """Simple constant-position prediction (no motion model here)."""
        return self.last_detection.bbox


# ---------------------------------------------------------------------------
# CameraTracker
# ---------------------------------------------------------------------------

class CameraTracker:
    """ByteTrack-style tracker returning detections with stable track IDs.

    Configuration keys:
        tracker.max_age          int
        tracker.min_hits         int
        tracker.iou_threshold    float
        tracker.max_distance     float   (pixel, for fall-back Euclidean gating)
    """

    def __init__(self, config: dict) -> None:
        tracker_cfg = config.get("tracker", {})
        self._max_age: int = int(tracker_cfg.get("max_age", 30))
        self._min_hits: int = int(tracker_cfg.get("min_hits", 3))
        self._iou_thresh: float = float(tracker_cfg.get("iou_threshold", 0.30))
        self._max_dist: float = float(tracker_cfg.get("max_distance", 150.0))
        self._high_conf_thresh: float = float(
            config.get("detector", {}).get("confidence_threshold", 0.45)
        )
        self._low_conf_thresh: float = 0.10

        self._detector = CameraDetector(config)
        self._tracks: Dict[int, _TrackState] = {}
        self._next_id: int = 0

    # ------------------------------------------------------------------
    @property
    def active_tracks(self) -> List[_TrackState]:
        return [t for t in self._tracks.values() if t.confirmed]

    # ------------------------------------------------------------------
    def update(
        self,
        frame: Optional[np.ndarray],
        timestamp: Optional[float] = None,
    ) -> List[Detection]:
        """Run detection + tracking, return confirmed tracks as Detections."""
        if timestamp is None:
            timestamp = time.time()

        raw_dets = self._detector.detect(frame, timestamp)

        # Split high / low confidence
        high_dets = [d for d in raw_dets if d.confidence >= self._high_conf_thresh]
        low_dets = [d for d in raw_dets if d.confidence < self._high_conf_thresh]

        # --- Stage 1: match high-confidence detections to active tracks ---
        track_ids = list(self._tracks.keys())
        unmatched_tracks, matched_pairs = self._match(track_ids, high_dets)

        # --- Stage 2: try to re-associate lost tracks with low-conf dets ---
        lost_track_ids = [
            tid for tid in unmatched_tracks if self._tracks[tid].misses < self._max_age
        ]
        _, matched_pairs2 = self._match(lost_track_ids, low_dets)
        matched_pairs.extend(matched_pairs2)

        matched_track_ids = {tid for tid, _ in matched_pairs}

        # Update matched tracks
        for tid, det in matched_pairs:
            t = self._tracks[tid]
            t.last_detection = det
            t.hits += 1
            t.misses = 0
            if t.hits >= self._min_hits:
                t.confirmed = True

        # Increment miss counter for unmatched tracks
        for tid in track_ids:
            if tid not in matched_track_ids:
                self._tracks[tid].misses += 1

        # Delete dead tracks
        self._tracks = {
            tid: t
            for tid, t in self._tracks.items()
            if t.misses <= self._max_age
        }

        # Spawn new tracks for unmatched high-conf detections
        matched_det_indices = {i for _, det in matched_pairs for i, d in enumerate(high_dets) if d is det}
        for i, det in enumerate(high_dets):
            if i not in matched_det_indices:
                self._tracks[self._next_id] = _TrackState(
                    track_id=self._next_id,
                    last_detection=det,
                )
                self._next_id += 1

        # Build output: confirmed tracks with stable IDs
        output: List[Detection] = []
        for tid, t in self._tracks.items():
            if t.confirmed:
                d = t.last_detection
                output.append(
                    Detection(
                        timestamp=d.timestamp,
                        track_id=tid,
                        class_id=d.class_id,
                        class_name=d.class_name,
                        confidence=d.confidence,
                        bbox=d.bbox,
                        depth_estimate=d.depth_estimate,
                    )
                )

        return output

    # ------------------------------------------------------------------
    def _match(
        self,
        track_ids: List[int],
        detections: List[Detection],
    ) -> Tuple[List[int], List[Tuple[int, Detection]]]:
        """Hungarian IoU matching; returns (unmatched_track_ids, matched_pairs)."""
        if not track_ids or not detections:
            return list(track_ids), []

        pred_boxes = [self._tracks[tid].predict_bbox() for tid in track_ids]
        det_boxes = [d.bbox for d in detections]
        iou_mat = _iou_matrix(pred_boxes, det_boxes)

        # Minimise cost = 1 - IoU
        cost = 1.0 - iou_mat
        row_ind, col_ind = linear_sum_assignment(cost)

        matched_pairs: List[Tuple[int, Detection]] = []
        matched_track_set: set = set()

        for r, c in zip(row_ind, col_ind):
            if iou_mat[r, c] >= self._iou_thresh:
                matched_pairs.append((track_ids[r], detections[c]))
                matched_track_set.add(track_ids[r])

        unmatched = [tid for tid in track_ids if tid not in matched_track_set]
        return unmatched, matched_pairs
