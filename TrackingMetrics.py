"""
evaluation/tracking_metrics.py

MOTA and ID-switch calculation.

References
----------
Bernardin & Stiefelhagen (2008) "Evaluating Multiple Object Tracking
Performance: The CLEAR MOT Metrics"
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------

def _euclidean_2d(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return float(np.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2))


def _match_frame(
    gt_ids: Sequence[int],
    gt_positions: Sequence[Tuple[float, float]],
    hyp_ids: Sequence[int],
    hyp_positions: Sequence[Tuple[float, float]],
    distance_threshold: float,
    prev_matches: Dict[int, int],  # gt_id -> hyp_id
) -> Tuple[Dict[int, int], int, int, int]:
    """
    Match one frame of ground-truth objects to hypotheses.

    Returns
    -------
    matches      : updated gt_id → hyp_id for this frame
    tp           : true positives
    fp           : false positives (unmatched hypotheses)
    fn           : false negatives (unmatched ground-truth)
    """
    gt_unmatched = set(range(len(gt_ids)))
    hyp_unmatched = set(range(len(hyp_ids)))
    matches: Dict[int, int] = {}

    # First, carry forward previous matches if still within threshold
    for gi, gid in enumerate(gt_ids):
        if gid in prev_matches:
            prev_hid = prev_matches[gid]
            if prev_hid in hyp_ids:
                hi = list(hyp_ids).index(prev_hid)
                if hi in hyp_unmatched and gi in gt_unmatched:
                    d = _euclidean_2d(gt_positions[gi], hyp_positions[hi])
                    if d <= distance_threshold:
                        matches[gid] = prev_hid
                        gt_unmatched.discard(gi)
                        hyp_unmatched.discard(hi)

    # Greedy nearest-neighbour for remaining
    for gi in list(gt_unmatched):
        best_d = distance_threshold
        best_hi = -1
        for hi in hyp_unmatched:
            d = _euclidean_2d(gt_positions[gi], hyp_positions[hi])
            if d < best_d:
                best_d = d
                best_hi = hi
        if best_hi >= 0:
            matches[gt_ids[gi]] = hyp_ids[best_hi]
            gt_unmatched.discard(gi)
            hyp_unmatched.discard(best_hi)

    tp = len(matches)
    fp = len(hyp_unmatched)
    fn = len(gt_unmatched)
    return matches, tp, fp, fn


# ---------------------------------------------------------------------------
# Public metrics
# ---------------------------------------------------------------------------

def id_switches(
    gt_sequence: Sequence[Dict],
    hyp_sequence: Sequence[Dict],
    distance_threshold: float = 2.0,
) -> int:
    """
    Count ID switches across a sequence.

    Parameters
    ----------
    gt_sequence  : list of per-frame dicts with keys 'ids' and 'positions'
                   e.g. [{'ids': [1,2], 'positions': [(x1,y1),(x2,y2)]}, ...]
    hyp_sequence : same structure for hypotheses (tracker output)
    distance_threshold : max distance (metres) for a match

    Returns
    -------
    Total number of ID switches.
    """
    n_idsw = 0
    prev_matches: Dict[int, int] = {}

    for gt_frame, hyp_frame in zip(gt_sequence, hyp_sequence):
        matches, _, _, _ = _match_frame(
            gt_frame["ids"],
            gt_frame["positions"],
            hyp_frame["ids"],
            hyp_frame["positions"],
            distance_threshold,
            prev_matches,
        )
        # Count switches: gt_id matched to a different hyp_id
        for gid, hid in matches.items():
            if gid in prev_matches and prev_matches[gid] != hid:
                n_idsw += 1
        prev_matches = matches

    return n_idsw


def mota(
    gt_sequence: Sequence[Dict],
    hyp_sequence: Sequence[Dict],
    distance_threshold: float = 2.0,
) -> float:
    """
    Multiple Object Tracking Accuracy (MOTA).

    MOTA = 1 − (FN + FP + IDSW) / Σ|GT|

    Parameters
    ----------
    gt_sequence, hyp_sequence : same format as id_switches()
    distance_threshold : matching threshold (metres)

    Returns
    -------
    MOTA score in (−∞, 1].  Negative values indicate very poor tracking.
    """
    total_gt = 0
    total_fn = 0
    total_fp = 0
    total_idsw = 0
    prev_matches: Dict[int, int] = {}

    for gt_frame, hyp_frame in zip(gt_sequence, hyp_sequence):
        matches, tp, fp, fn = _match_frame(
            gt_frame["ids"],
            gt_frame["positions"],
            hyp_frame["ids"],
            hyp_frame["positions"],
            distance_threshold,
            prev_matches,
        )
        for gid, hid in matches.items():
            if gid in prev_matches and prev_matches[gid] != hid:
                total_idsw += 1

        total_gt += len(gt_frame["ids"])
        total_fn += fn
        total_fp += fp
        prev_matches = matches

    if total_gt == 0:
        return 0.0

    return 1.0 - (total_fn + total_fp + total_idsw) / total_gt
