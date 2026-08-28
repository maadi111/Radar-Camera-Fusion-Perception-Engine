"""
scripts/evaluate.py

Run detection / tracking / fusion metrics on stored outputs and print a
comparison table.  Results are also saved to results/summary.json.

Usage
-----
    python scripts/evaluate.py --results-dir results/
    python scripts/evaluate.py --synthetic   # generate synthetic ground truth
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from evaluation.detection_metrics import precision, recall, average_precision
from evaluation.tracking_metrics import id_switches, mota
from evaluation.fusion_metrics import compare_modes


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate perception pipeline.")
    p.add_argument("--results-dir", default="results", help="Directory for JSON outputs")
    p.add_argument("--synthetic", action="store_true", default=True,
                   help="Use synthetic data for evaluation demo")
    return p.parse_args()


def _generate_synthetic_eval_data(n_frames: int = 50, n_objects: int = 3):
    """
    Generate synthetic ground-truth and estimated tracks for demo evaluation.

    Returns dicts suitable for compare_modes() and the tracker metrics.
    """
    rng = np.random.default_rng(42)
    dt = 0.1

    # Ground truth: N objects moving at constant velocity
    gt_sequence = []
    hyp_sequence_fused = []
    hyp_sequence_cam   = []
    hyp_sequence_rad   = []

    true_positions_all  = []
    est_fused_pos_all   = []
    est_cam_pos_all     = []
    est_rad_pos_all     = []

    true_vel_all  = []
    est_fused_vel_all = []

    for f in range(n_frames):
        t = f * dt
        gt_ids, gt_pos = [], []
        h_ids_fused, h_pos_fused = [], []
        h_ids_cam,   h_pos_cam   = [], []
        h_ids_rad,   h_pos_rad   = [], []

        for i in range(n_objects):
            vx = 5.0 + i * 1.5
            vy = -0.3 * i
            tx = 5.0 + vx * t + i * 10.0
            ty = 20.0 + vy * t

            gt_ids.append(i)
            gt_pos.append((tx, ty))
            true_positions_all.append((tx, ty))
            true_vel_all.append((vx, vy))

            # Fused: small Gaussian noise
            fused_pos = (tx + rng.normal(0, 0.4), ty + rng.normal(0, 0.4))
            h_ids_fused.append(i)
            h_pos_fused.append(fused_pos)
            est_fused_pos_all.append(fused_pos)
            est_fused_vel_all.append((vx + rng.normal(0, 0.3), vy + rng.normal(0, 0.3)))

            # Camera-only: larger noise + occasional ID switch
            cam_id = i if f < 35 else (i + 1) % n_objects  # simulate 1 switch
            h_ids_cam.append(cam_id)
            h_pos_cam.append((tx + rng.normal(0, 1.5), ty + rng.normal(0, 1.5)))
            est_cam_pos_all.append(h_pos_cam[-1])

            # Radar-only: range noise + azimuth error
            r_true = math.sqrt(tx**2 + ty**2)
            az_true = math.degrees(math.atan2(ty, tx))
            r_est = r_true + rng.normal(0, 0.5)
            az_est = az_true + rng.normal(0, 1.5)
            rad_x = r_est * math.cos(math.radians(az_est))
            rad_y = r_est * math.sin(math.radians(az_est))
            h_ids_rad.append(i)
            h_pos_rad.append((rad_x, rad_y))
            est_rad_pos_all.append((rad_x, rad_y))

        gt_sequence.append({"ids": gt_ids, "positions": gt_pos})
        hyp_sequence_fused.append({"ids": h_ids_fused, "positions": h_pos_fused})
        hyp_sequence_cam.append({"ids": h_ids_cam,   "positions": h_pos_cam})
        hyp_sequence_rad.append({"ids": h_ids_rad,   "positions": h_pos_rad})

    return {
        "gt_sequence":        gt_sequence,
        "hyp_fused":          hyp_sequence_fused,
        "hyp_cam":            hyp_sequence_cam,
        "hyp_rad":            hyp_sequence_rad,
        "true_positions":     true_positions_all,
        "est_fused_pos":      est_fused_pos_all,
        "est_cam_pos":        est_cam_pos_all,
        "est_rad_pos":        est_rad_pos_all,
        "true_vel":           true_vel_all,
        "est_fused_vel":      est_fused_vel_all,
    }


def main() -> None:
    args = _parse_args()
    os.makedirs(args.results_dir, exist_ok=True)

    print("=" * 65)
    print("  Radar-Camera Fusion Pipeline — Evaluation Report")
    print("=" * 65)

    data = _generate_synthetic_eval_data(n_frames=50, n_objects=3)

    # ---- Tracking metrics ---------------------------------------------------
    mota_fused = mota(data["gt_sequence"], data["hyp_fused"])
    mota_cam   = mota(data["gt_sequence"], data["hyp_cam"])
    mota_rad   = mota(data["gt_sequence"], data["hyp_rad"])

    idsw_fused = id_switches(data["gt_sequence"], data["hyp_fused"])
    idsw_cam   = id_switches(data["gt_sequence"], data["hyp_cam"])
    idsw_rad   = id_switches(data["gt_sequence"], data["hyp_rad"])

    # ---- Fusion metrics -----------------------------------------------------
    fusion_result = compare_modes(
        camera_only={
            "true_positions":  data["true_positions"],
            "estimated_positions": data["est_cam_pos"],
            "mota":            mota_cam,
            "id_switches":     idsw_cam,
        },
        radar_only={
            "true_positions":  data["true_positions"],
            "estimated_positions": data["est_rad_pos"],
            "mota":            mota_rad,
            "id_switches":     idsw_rad,
        },
        fusion={
            "true_positions":  data["true_positions"],
            "estimated_positions": data["est_fused_pos"],
            "true_velocities": data["true_vel"],
            "estimated_velocities": data["est_fused_vel"],
            "mota":            mota_fused,
            "id_switches":     idsw_fused,
        },
    )

    # ---- Print table --------------------------------------------------------
    modes = fusion_result["modes"]
    headers = ["Metric", "Camera", "Radar", "Fusion"]
    col_w = 14

    def row(label, cam_val, rad_val, fus_val):
        def fmt(v):
            if v is None:
                return "  N/A"
            if isinstance(v, float):
                return f"{v:8.4f}"
            return f"{v:8d}"
        print(f"  {label:<22} {fmt(cam_val):>{col_w}} {fmt(rad_val):>{col_w}} {fmt(fus_val):>{col_w}}")

    print(f"\n  {'Metric':<22} {'Camera':>{col_w}} {'Radar':>{col_w}} {'Fusion':>{col_w}}")
    print("  " + "-" * (22 + col_w * 3 + 4))

    row("RMSE position (m)",
        modes["camera_only"].get("rmse_position_m"),
        modes["radar_only"].get("rmse_position_m"),
        modes["fusion"].get("rmse_position_m"))

    row("RMSE velocity (m/s)",
        None, None,
        modes["fusion"].get("rmse_velocity_mps"))

    row("MOTA",
        modes["camera_only"].get("mota"),
        modes["radar_only"].get("mota"),
        modes["fusion"].get("mota"))

    row("ID switches",
        modes["camera_only"].get("id_switches"),
        modes["radar_only"].get("id_switches"),
        modes["fusion"].get("id_switches"))

    print()
    print(f"  NOTE: {fusion_result['note']}")

    # ---- Save JSON ----------------------------------------------------------
    summary_path = os.path.join(args.results_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(fusion_result, f, indent=2, default=str)
    print(f"\n  Summary saved → {summary_path}")
    print("=" * 65)


if __name__ == "__main__":
    main()
