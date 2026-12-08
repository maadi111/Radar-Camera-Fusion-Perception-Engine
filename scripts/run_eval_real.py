"""
scripts/run_eval_real.py

Per-frame evaluation on the real Astyx HiRes2019 data:

    camera_flat : YOLO foot-point -> flat-road ground intersection
    camera      : YOLO box width -> range via nominal vehicle width, on the pixel ray
    radar-only  : DBSCAN clusters of the real radar point cloud
    fusion      : camera detection confirmed by a radar cluster (bearing gate +
                  Hungarian), position from an EKF that takes the radar
                  range/azimuth fix, then a bearing-only camera update

Every mode is scored the same way against the labelled vehicles that are
inside the camera field of view: Hungarian match with a distance gate, then
precision / recall / position error on the matched pairs.

Frames in this dataset have no timestamps and are not a continuous drive, so
each frame is evaluated independently (no cross-frame tracking).

    python scripts/run_real_yolo.py
    python scripts/run_eval_real.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.cluster import DBSCAN

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from association.cost_matrix import INF_COST  # noqa: E402
from association.hungarian import HungarianAssociation  # noqa: E402
from fusion.ekf import ExtendedKalmanFilter  # noqa: E402
from perception.radar.astyx import AstyxDataset, AstyxFrame  # noqa: E402

IMG_W, IMG_H = 2048, 618
RANGE_BINS = [(5, 20), (20, 40), (40, 70)]


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------

# nominal real-world vehicle widths (m) used for the monocular width -> range cue
VEHICLE_WIDTH_M = {"car": 1.85, "truck": 2.5, "bus": 2.55, "motorcycle": 0.8}


def camera_estimates(fr: AstyxFrame, dets: List[dict], ground_z: float, r_lo: float, r_hi: float):
    """Two monocular position estimates per YOLO vehicle box, plus its exact bearing.

    pos_flat : foot-point ray intersected with a flat road plane at ``ground_z``
    pos_wid  : box pixel width -> depth via a nominal vehicle width, placed on the
               pixel ray (better on sloped roads, where the flat-road plane is wrong)
    """
    fx = float(fr.K[0, 0])
    out = []
    for d in dets:
        x1, y1, x2, y2 = d["bbox"]
        u, v = 0.5 * (x1 + x2), y2
        ray = fr.pixel_ray_ref(u, v)
        bearing = math.degrees(math.atan2(ray[1], ray[0]))

        p = fr.pixel_to_ground(u, v, ground_z)
        pos_flat = None if p is None else p[:2]
        if pos_flat is not None and not (r_lo <= float(np.hypot(*pos_flat)) <= r_hi):
            pos_flat = None

        pos_wid = None
        w_px = x2 - x1
        if w_px > 4:
            depth = fx * VEHICLE_WIDTH_M.get(d["class_name"], 1.85) / w_px   # along optical axis
            d_cam = np.linalg.inv(fr.K) @ np.array([u, v, 1.0])             # z-component == 1
            q = fr.cam_center + fr.T_cam_to_ref[:3, :3] @ (d_cam * depth)
            if r_lo <= float(np.hypot(q[0], q[1])) <= r_hi:
                pos_wid = q[:2]
        out.append({"pos_flat": pos_flat, "pos": pos_wid, "bearing": bearing,
                    "conf": d["conf"], "bbox": d["bbox"]})
    return out


def radar_clusters(fr: AstyxFrame, r_lo: float, r_hi: float, eps: float, min_pts: int):
    """DBSCAN over radar returns that land inside the camera image."""
    pts = fr.radar
    if len(pts) == 0:
        return []
    keep = []
    for k, p in enumerate(pts):
        if p[0] <= 0 or not (-3.0 <= p[2] <= 4.0):
            continue
        r = math.hypot(p[0], p[1])
        if not (r_lo <= r <= r_hi):
            continue
        uv = fr.ref_to_pixel(p[:3])
        if uv is None or not (0 <= uv[0] < IMG_W):
            continue
        keep.append(k)
    if len(keep) < min_pts:
        return []
    sel = pts[keep]
    labels = DBSCAN(eps=eps, min_samples=min_pts).fit_predict(sel[:, :2])
    out = []
    for lab in sorted(set(labels) - {-1}):
        c = sel[labels == lab]
        w = np.maximum(c[:, 4], 1.0)
        xy = (c[:, :2] * w[:, None]).sum(0) / w.sum()
        out.append({
            "pos": xy,
            "range": float(np.hypot(*xy)),
            "az": math.degrees(math.atan2(xy[1], xy[0])),
            "vr": float(np.average(c[:, 3], weights=w)),
            "n": int(len(c)),
        })
    return out


def fuse(cams, clusters, gate_deg: float, cam_bearing_sigma_deg: float, range_tol: float):
    """Camera detections confirmed by radar clusters -> EKF position.

    A bearing gate alone cannot resolve range (guard-rails and buildings sit on
    the same line of sight), so the association cost combines the bearing
    difference with agreement between the radar range and the camera's
    box-width range.  Solved globally with the repo's Hungarian matcher.
    Unconfirmed camera detections keep their camera estimate; unconfirmed radar
    clusters are dropped because a bare cluster cannot be told apart from
    clutter.
    """
    fused = []
    used_cam = set()
    if cams and clusters:
        cost = np.full((len(cams), len(clusters)), INF_COST)
        for i, c in enumerate(cams):
            if c["pos"] is None:
                continue
            r_cam = float(np.hypot(*c["pos"]))
            for j, k in enumerate(clusters):
                db = abs((c["bearing"] - k["az"] + 180.0) % 360.0 - 180.0)
                dr = abs(k["range"] - r_cam) / max(4.0, range_tol * r_cam)
                if db <= gate_deg and dr <= 1.0:
                    cost[i, j] = db / gate_deg + dr
        rows, cols = HungarianAssociation(max_cost=3.0).assign(cost)
        for i, j in zip(rows, cols):
            c, k = cams[i], clusters[j]
            ekf = ExtendedKalmanFilter(
                x0=np.array([c["pos"][0], c["pos"][1], 0.0, 0.0]),
                P0=np.diag([6.0**2, 6.0**2, 25.0, 25.0]),
            )
            ekf.update_radar(k["range"], k["az"])                       # radar range + coarse bearing
            r_now = float(np.hypot(*ekf.position))
            sig = math.radians(cam_bearing_sigma_deg)
            ekf.update_radar(r_now, c["bearing"],                       # bearing-only camera fix
                             R_override=np.diag([1e6, sig * sig]))
            fused.append({"pos": ekf.position.copy(), "confirmed": True, "vr": k["vr"], "cam": int(i), "cluster": int(j)})
            used_cam.add(int(i))
    for i, c in enumerate(cams):
        if i not in used_cam and c["pos"] is not None:
            fused.append({"pos": c["pos"], "confirmed": False, "vr": None, "cam": int(i), "cluster": None})
    return fused


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score_frame(est_xy: List[np.ndarray], gt_xy: List[np.ndarray], gate_m: float):
    """Hungarian match estimates to ground truth; returns (pairs, n_est, n_gt)."""
    if not est_xy or not gt_xy:
        return [], len(est_xy), len(gt_xy)
    cost = np.full((len(est_xy), len(gt_xy)), INF_COST)
    for i, e in enumerate(est_xy):
        for j, g in enumerate(gt_xy):
            d = float(np.linalg.norm(e - g))
            if d <= gate_m:
                cost[i, j] = d
    rows, cols = HungarianAssociation(max_cost=gate_m + 1e-6).assign(cost)
    pairs = [(int(i), int(j), float(cost[i, j])) for i, j in zip(rows, cols)]
    return pairs, len(est_xy), len(gt_xy)


def summarize(errs: List[float], rng: List[float], dxs: List[float], tp: int, n_est: int, n_gt: int):
    e = np.asarray(errs) if errs else np.zeros(0)
    return {
        "tp": tp, "n_est": n_est, "n_gt": n_gt,
        "precision": tp / n_est if n_est else 0.0,
        "recall": tp / n_gt if n_gt else 0.0,
        "rmse_m": float(np.sqrt((e**2).mean())) if len(e) else None,
        "mae_m": float(e.mean()) if len(e) else None,
        "median_m": float(np.median(e)) if len(e) else None,
        "range_bias_m": float(np.mean(dxs)) if dxs else None,
        "rmse_by_range": {
            f"{lo}-{hi}m": (
                float(np.sqrt(np.mean([x**2 for x, r in zip(errs, rng) if lo <= r < hi])))
                if any(lo <= r < hi for r in rng) else None
            ) for lo, hi in RANGE_BINS
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--data", default="data/raw/astyx_hires2019")
    ap.add_argument("--dets", default="data/processed/real_yolo_detections.json")
    ap.add_argument("--out", default="output/real_summary.json")
    ap.add_argument("--frames-out", default="output/real_frames.json")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--ground-z", type=float, default=-0.18,
                    help="flat-road height in the reference frame (median label base height)")
    ap.add_argument("--range", type=float, nargs=2, default=(5.0, 70.0))
    ap.add_argument("--match-gate", type=float, default=4.0, help="metres")
    ap.add_argument("--bearing-gate", type=float, default=3.0, help="degrees")
    ap.add_argument("--cam-bearing-sigma", type=float, default=0.5, help="degrees")
    ap.add_argument("--range-tol", type=float, default=0.35, help="relative radar-vs-camera range tolerance")
    ap.add_argument("--eps", type=float, default=1.5)
    ap.add_argument("--min-pts", type=int, default=4)
    args = ap.parse_args()

    ds = AstyxDataset(args.data)
    with open(args.dets) as fh:
        det_by_frame: Dict[str, List[dict]] = json.load(fh)["frames"]
    r_lo, r_hi = args.range
    n = len(ds) if not args.max_frames else min(args.max_frames, len(ds))

    modes = ("camera_flat", "camera", "radar", "fusion")
    acc = {m: {"errs": [], "rng": [], "dx": [], "tp": 0, "n_est": 0, "n_gt": 0} for m in modes}
    frames_out = []
    n_confirmed = 0

    for i in range(n):
        fr = ds.frame(i)
        # labelled vehicles inside the camera view and range window
        gt = []
        for o in fr.gt:
            c = np.asarray(o["center3d"], dtype=float)
            uv = fr.ref_to_pixel(c)
            r = float(np.hypot(c[0], c[1]))
            if uv and 0 <= uv[0] < IMG_W and 0 <= uv[1] < IMG_H and r_lo <= r <= r_hi and c[0] > 0:
                gt.append(c[:2])

        cams = camera_estimates(fr, det_by_frame.get(str(fr.index), []), args.ground_z, r_lo, r_hi)
        clusters = radar_clusters(fr, r_lo, r_hi, args.eps, args.min_pts)
        fused = fuse(cams, clusters, args.bearing_gate, args.cam_bearing_sigma, args.range_tol)
        n_confirmed += sum(f["confirmed"] for f in fused)

        ests = {
            "camera_flat": [c["pos_flat"] for c in cams if c["pos_flat"] is not None],
            "camera": [c["pos"] for c in cams if c["pos"] is not None],
            "radar": [k["pos"] for k in clusters],
            "fusion": [f["pos"] for f in fused],
        }
        rec = {"frame": fr.index, "gt": [g.tolist() for g in gt], "est": {}}
        for m in modes:
            pairs, ne, ng = score_frame(ests[m], gt, args.match_gate)
            a = acc[m]
            a["tp"] += len(pairs)
            a["n_est"] += ne
            a["n_gt"] += ng
            for ei, gj, d in pairs:
                a["errs"].append(d)
                a["rng"].append(float(np.hypot(*gt[gj])))
                a["dx"].append(float(np.hypot(*ests[m][ei]) - np.hypot(*gt[gj])))
            rec["est"][m] = {
                "pos": [np.asarray(p).tolist() for p in ests[m]],
                "matched": [[ei, gj] for ei, gj, _ in pairs],
            }
        rec["clusters"] = [{"pos": k["pos"].tolist(), "n": k["n"], "vr": k["vr"]} for k in clusters]
        rec["fused_confirmed"] = [bool(f["confirmed"]) for f in fused]
        frames_out.append(rec)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{n} frames")

    summary = {
        "dataset": "Astyx HiRes2019",
        "frames": n,
        "protocol": {
            "evaluated_targets": "labelled vehicles inside camera FOV, range "
                                 f"{r_lo:.0f}-{r_hi:.0f} m",
            "match_gate_m": args.match_gate, "bearing_gate_deg": args.bearing_gate,
            "ground_z": args.ground_z, "dbscan": {"eps": args.eps, "min_samples": args.min_pts},
            "note": "frames are independent snapshots (dataset has no timestamps)",
        },
        "modes": {m: summarize(a["errs"], a["rng"], a["dx"], a["tp"], a["n_est"], a["n_gt"])
                  for m, a in acc.items()},
        "fusion_confirmed_by_radar": n_confirmed,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(summary, fh, indent=2)
    with open(args.frames_out, "w") as fh:
        json.dump(frames_out, fh)

    print(f"\n{n} frames | targets = labelled vehicles in camera FOV, {r_lo:.0f}-{r_hi:.0f} m\n")
    hdr = f"{'mode':<8}{'GT':>6}{'est':>7}{'TP':>6}{'prec':>7}{'recall':>8}{'RMSE m':>9}{'MAE m':>8}{'med m':>8}{'rng bias':>10}"
    print(hdr)
    print("-" * len(hdr))
    for m in modes:
        s = summary["modes"][m]
        f = lambda v: "   -" if v is None else f"{v:.2f}"  # noqa: E731
        print(f"{m:<8}{s['n_gt']:>6}{s['n_est']:>7}{s['tp']:>6}{s['precision']:>7.2f}{s['recall']:>8.2f}"
              f"{f(s['rmse_m']):>9}{f(s['mae_m']):>8}{f(s['median_m']):>8}{f(s['range_bias_m']):>10}")
    print(f"\nRMSE by range bin: " + " | ".join(
        f"{m}: " + ", ".join(f"{k} {('-' if v is None else f'{v:.1f}')}" for k, v in summary["modes"][m]["rmse_by_range"].items())
        for m in modes))
    print(f"fusion detections confirmed by a radar cluster: {n_confirmed}")


if __name__ == "__main__":
    main()
