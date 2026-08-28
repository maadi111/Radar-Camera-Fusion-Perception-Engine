"""
evaluation/fusion_metrics.py

RMSE and modal comparison metrics.

NOTE
----
All numeric results in compare_modes() are populated from *actual*
experiment data passed in by the caller.  This module never fabricates
numbers.  Run scripts/evaluate.py to produce real results.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from numpy.typing import NDArray


def rmse_position(
    true_positions: Sequence[Tuple[float, float]],
    estimated_positions: Sequence[Tuple[float, float]],
) -> float:
    """
    Root-mean-square error of 2-D position estimates.

    Parameters
    ----------
    true_positions      : list of (x_true, y_true)
    estimated_positions : list of (x_est,  y_est)

    Returns
    -------
    RMSE in metres.
    """
    if len(true_positions) == 0:
        return float("nan")

    errors = [
        (t[0] - e[0]) ** 2 + (t[1] - e[1]) ** 2
        for t, e in zip(true_positions, estimated_positions)
    ]
    return float(np.sqrt(np.mean(errors)))


def rmse_velocity(
    true_velocities: Sequence[Tuple[float, float]],
    estimated_velocities: Sequence[Tuple[float, float]],
) -> float:
    """
    Root-mean-square error of 2-D velocity estimates.

    Parameters
    ----------
    true_velocities      : list of (vx_true, vy_true)
    estimated_velocities : list of (vx_est,  vy_est)

    Returns
    -------
    RMSE in m·s⁻¹.
    """
    if len(true_velocities) == 0:
        return float("nan")

    errors = [
        (t[0] - e[0]) ** 2 + (t[1] - e[1]) ** 2
        for t, e in zip(true_velocities, estimated_velocities)
    ]
    return float(np.sqrt(np.mean(errors)))


def compare_modes(
    camera_only: Optional[Dict[str, Any]] = None,
    radar_only: Optional[Dict[str, Any]] = None,
    fusion: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Assemble a structured comparison of camera-only, radar-only, and
    fused-sensor performance.

    Each input dict should contain keys produced by an experiment run:
        'true_positions'       : list[(float, float)]
        'estimated_positions'  : list[(float, float)]
        'true_velocities'      : list[(float, float)]   (optional)
        'estimated_velocities' : list[(float, float)]   (optional)
        'mota'                 : float
        'id_switches'          : int
        'average_precision'    : float

    Parameters
    ----------
    camera_only : results from camera-only pipeline (or None)
    radar_only  : results from radar-only pipeline  (or None)
    fusion      : results from fused pipeline       (or None)

    Returns
    -------
    Structured dict ready for JSON serialisation and tabular printing.

    IMPORTANT
    ---------
    Numbers are derived from the caller's data; none are hardcoded here.
    Run ``python scripts/evaluate.py`` to populate real values.
    """
    result: Dict[str, Any] = {
        "modes": {},
        "note": (
            "Numbers reflect actual experiment results. "
            "Do not interpret placeholder None values as real performance data."
        ),
    }

    for name, data in [
        ("camera_only", camera_only),
        ("radar_only",  radar_only),
        ("fusion",      fusion),
    ]:
        if data is None:
            result["modes"][name] = {"available": False}
            continue

        tp = data.get("true_positions", [])
        ep = data.get("estimated_positions", [])
        tv = data.get("true_velocities", [])
        ev = data.get("estimated_velocities", [])

        entry: Dict[str, Any] = {"available": True}
        entry["rmse_position_m"]  = rmse_position(tp, ep) if tp and ep else None
        entry["rmse_velocity_mps"] = rmse_velocity(tv, ev) if tv and ev else None
        entry["mota"]              = data.get("mota")
        entry["id_switches"]       = data.get("id_switches")
        entry["average_precision"] = data.get("average_precision")

        result["modes"][name] = entry

    return result
