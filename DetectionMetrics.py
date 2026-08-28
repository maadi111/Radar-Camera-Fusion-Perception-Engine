"""
evaluation/detection_metrics.py

Detection evaluation using IoU-based matching.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np


def _iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """
    Compute Intersection over Union of two bounding boxes.

    Parameters
    ----------
    box_a, box_b : [x1, y1, x2, y2]

    Returns
    -------
    IoU in [0, 1]
    """
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _match_detections(
    gt_boxes: Sequence[Sequence[float]],
    pred_boxes: Sequence[Sequence[float]],
    iou_threshold: float = 0.5,
) -> Tuple[List[bool], int]:
    """
    Greedily match predicted boxes to ground-truth boxes.

    Returns
    -------
    matched : list[bool] of length len(pred_boxes) – True if TP
    n_gt    : number of ground-truth boxes
    """
    matched_gt: set = set()
    is_tp: List[bool] = []

    for pred in pred_boxes:
        best_iou = iou_threshold
        best_j = -1
        for j, gt in enumerate(gt_boxes):
            if j in matched_gt:
                continue
            iou_val = _iou(pred, gt)
            if iou_val >= best_iou:
                best_iou = iou_val
                best_j = j
        if best_j >= 0:
            matched_gt.add(best_j)
            is_tp.append(True)
        else:
            is_tp.append(False)

    return is_tp, len(gt_boxes)


def precision(
    gt_boxes: Sequence[Sequence[float]],
    pred_boxes: Sequence[Sequence[float]],
    iou_threshold: float = 0.5,
) -> float:
    """
    Precision = TP / (TP + FP).

    Parameters
    ----------
    gt_boxes   : list of ground-truth bounding boxes [x1, y1, x2, y2]
    pred_boxes : list of predicted bounding boxes
    iou_threshold : minimum IoU to count as a true positive

    Returns
    -------
    Precision in [0, 1], or 0 if no predictions.
    """
    if not pred_boxes:
        return 0.0
    is_tp, _ = _match_detections(gt_boxes, pred_boxes, iou_threshold)
    tp = sum(is_tp)
    return tp / len(pred_boxes)


def recall(
    gt_boxes: Sequence[Sequence[float]],
    pred_boxes: Sequence[Sequence[float]],
    iou_threshold: float = 0.5,
) -> float:
    """
    Recall = TP / (TP + FN).

    Returns
    -------
    Recall in [0, 1], or 0 if no ground-truth boxes.
    """
    if not gt_boxes:
        return 0.0
    is_tp, n_gt = _match_detections(gt_boxes, pred_boxes, iou_threshold)
    tp = sum(is_tp)
    return tp / n_gt


def average_precision(
    gt_boxes: Sequence[Sequence[float]],
    pred_boxes: Sequence[Sequence[float]],
    pred_scores: Sequence[float],
    iou_threshold: float = 0.5,
) -> float:
    """
    11-point interpolated Average Precision (VOC-style).

    Parameters
    ----------
    gt_boxes    : ground-truth bounding boxes
    pred_boxes  : predicted bounding boxes (parallel to pred_scores)
    pred_scores : confidence scores for each predicted box
    iou_threshold : IoU threshold for TP matching

    Returns
    -------
    AP in [0, 1]
    """
    if not gt_boxes or not pred_boxes:
        return 0.0

    # Sort by descending score
    order = np.argsort(pred_scores)[::-1]
    sorted_boxes = [pred_boxes[i] for i in order]

    is_tp, n_gt = _match_detections(gt_boxes, sorted_boxes, iou_threshold)

    # Accumulate precision / recall curve
    tp_cumsum = np.cumsum(is_tp).astype(float)
    fp_cumsum = np.cumsum([not t for t in is_tp]).astype(float)
    prec = tp_cumsum / (tp_cumsum + fp_cumsum)
    rec  = tp_cumsum / n_gt

    # 11-point interpolation
    ap = 0.0
    for thr in np.linspace(0.0, 1.0, 11):
        mask = rec >= thr
        ap += float(prec[mask].max()) if mask.any() else 0.0
    return ap / 11.0
