"""
scripts/run_fusion.py

END-TO-END fusion demo.

Builds a synthetic scene with N cars approaching the camera, runs:
  - SyntheticDetector  (camera)
  - SyntheticRadarSource  (radar)
  - TemporalAligner
  - SpatialGater + HungarianAssociation
  - FusionEngine  (EKF)
  - MultiObjectTracker
  - FusedViewer  →  output/demo.mp4

Usage
-----
    python scripts/run_fusion.py --mode synthetic
    python scripts/run_fusion.py --mode synthetic --n-frames 100 --fps 10
    python scripts/run_fusion.py --mode synthetic --frame-every 5
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from perception.camera.detector import SyntheticDetector
from perception.radar.synthetic import SyntheticRadarSource
from synchronization.temporal_alignment import TemporalAligner
from association.gating import SpatialGate
from association.hungarian import HungarianAssociation
from association.cost_matrix import CostMatrixBuilder
from fusion.fusion_engine import FusionEngine
from tracking.multi_object_tracker import MultiObjectTracker


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="End-to-end radar-camera fusion demo.")
    p.add_argument("--mode", default="synthetic", choices=["synthetic"],
                   help="Data mode (currently only 'synthetic' is supported)")
    p.add_argument("--n-frames", type=int, default=80, help="Total frames to simulate")
    p.add_argument("--fps", type=float, default=10.0, help="Simulation FPS")
    p.add_argument("--n-cars", type=int, default=3, help="Number of synthetic cars")
    p.add_argument("--frame-every", type=int, default=10,
                   help="Print fused state every K frames")
    p.add_argument("--output", default="output/demo.mp4", help="Output video path")
    p.add_argument("--no-video", action="store_true", help="Skip video writing")
    p.add_argument("--width", type=int, default=1280, help="Output frame width")
    p.add_argument("--height", type=int, default=960, help="Output frame height")
    return p.parse_args()


def _make_scene_frame(
    frame_idx: int,
    n_cars: int,
    img_h: int = 480,
    img_w: int = 640,
) -> np.ndarray:
    """Generate a synthetic BGR camera frame with moving car rectangles."""
    frame = np.full((img_h, img_w, 3), (30, 30, 30), dtype=np.uint8)
    for i in range(n_cars):
        t = frame_idx / 80.0
        x = int((0.15 + i * 0.28 + t * 0.12 * (i % 2 or -1)) * img_w) % img_w
        y = int((0.4 + i * 0.08) * img_h)
        w, h = 80, 50
        colour = [(80, 160, 255), (255, 180, 80), (80, 255, 160)][i % 3]
        try:
            import cv2
            cv2.rectangle(frame, (x, y), (x + w, y + h), colour, -1)
            cv2.putText(frame, f"C{i}", (x + 5, y + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        except ImportError:
            pass
    return frame


def _camera_world_positions_from_dets(dets, img_w=640, img_h=480):
    """
    Very rough inverse projection: map bbox_bottom_center → world (x,y).
    Assumes a pinhole camera looking forward with a fixed homography
    approximation suitable for demo purposes only.
    """
    positions = {}
    for det in dets:
        bc = getattr(det, "bbox_bottom_center", None) or getattr(det, "bbox_center", (img_w / 2, img_h / 2))
        # Normalise to [-1, 1]
        nx = (bc[0] - img_w / 2) / (img_w / 2)
        # Depth proportional to vertical position (bottom = closer)
        depth = max(5.0, 50.0 * (1.0 - bc[1] / img_h))
        wx = nx * depth * 0.5
        wy = depth
        positions[det.track_id] = (wx, wy)
    return positions


def main() -> None:
    args = _parse_args()
    dt = 1.0 / args.fps
    cam_h, cam_w = 480, 640

    # Components
    detector = SyntheticDetector(image_width=cam_w, image_height=cam_h, num_vehicles=args.n_cars)
    radar    = SyntheticRadarSource({"synthetic": {"num_vehicles": args.n_cars, "update_rate_hz": args.fps}})
    aligner  = TemporalAligner(max_dt=dt * 1.5)
    gater    = SpatialGate(max_distance_m=15.0)
    matcher  = HungarianAssociation()
    cost_builder = CostMatrixBuilder()
    engine   = FusionEngine()
    tracker  = MultiObjectTracker(max_age=20, min_hits=2)

    # Video writer setup
    writer = None
    if not args.no_video:
        try:
            import cv2
            os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(
                args.output, fourcc, args.fps,
                (args.width, args.height)
            )
            if not writer.isOpened():
                print(f"[run_fusion] WARNING: Could not open VideoWriter for '{args.output}'")
                writer = None
        except ImportError:
            print("[run_fusion] cv2 not available; skipping video output.")

    # Viewer (lazy import to avoid cv2 dependency at module level)
    viewer = None
    try:
        from visualization.fused_view import FusedViewer
        viewer = FusedViewer(
            output_width=args.width,
            output_height=args.height,
        )
    except Exception as exc:
        print(f"[run_fusion] FusedViewer unavailable: {exc}")

    print(f"[run_fusion] Starting  mode={args.mode}  cars={args.n_cars}  "
          f"frames={args.n_frames}  fps={args.fps}")
    if writer:
        print(f"[run_fusion] Writing video → {args.output}")

    for frame_idx in range(args.n_frames):
        timestamp = frame_idx * dt
        frame = _make_scene_frame(frame_idx, args.n_cars, cam_h, cam_w)

        # --- Camera ---
        cam_dets = detector.detect(frame, timestamp=timestamp)

        # --- Radar ---
        rad_dets = radar.get_detections(timestamp=timestamp)

        # --- Temporal alignment ---
        aligned = aligner.align(cam_dets, timestamp, rad_dets, timestamp)

        # --- World positions from camera ---
        cam_world = _camera_world_positions_from_dets(cam_dets, cam_w, cam_h)

        # --- Spatial gating + Hungarian association ---
        # Build (camera_track_id, radar_det_idx) pairs
        associations: list = []
        if cam_dets and rad_dets:
            try:
                cam_positions = [(cam_world[d.track_id][0], cam_world[d.track_id][1])
                                 for d in cam_dets if d.track_id in cam_world]
                rad_positions = [
                    (rd.range * math.cos(math.radians(rd.azimuth)),
                     rd.range * math.sin(math.radians(rd.azimuth)))
                    for rd in rad_dets
                ]
                if cam_positions and rad_positions:
                    cost_matrix = cost_builder.build(cam_positions, rad_positions)
                    row_ind, col_ind = matcher.assign(cost_matrix)
                    cam_ids = [d.track_id for d in cam_dets if d.track_id in cam_world]
                    for ri, ci in zip(row_ind, col_ind):
                        if ri < len(cam_ids):
                            associations.append((cam_ids[ri], ci))
            except Exception as exc:
                print(f"[run_fusion] association skipped at frame {frame_idx}: {exc!r}")

        # --- EKF fusion step ---
        fused_states = engine.step(
            timestamp=timestamp,
            dt=dt,
            camera_dets=cam_dets,
            radar_dets=rad_dets,
            associations=associations,
            camera_world_positions=cam_world,
        )

        # --- Multi-object tracker ---
        active_tracks = tracker.update(fused_states, timestamp)

        # --- Print keyframe status ---
        if frame_idx % args.frame_every == 0:
            print(f"\n--- Keyframe t={timestamp:.2f}s ---")
            for fs in fused_states:
                px, py, _ = fs.position
                vx, vy    = fs.velocity
                print(
                    f"  Obj #{fs.object_id:2d}  "
                    f"pos=({px:6.1f},{py:6.1f})m  "
                    f"vel=({vx:5.2f},{vy:5.2f})m/s  "
                    f"range={fs.range:5.1f}m  "
                    f"src={fs.source.name}"
                )

        # --- Render & write composite frame ---
        if viewer is not None and writer is not None:
            try:
                composite = viewer.render(frame, cam_dets, rad_dets, fused_states)
                writer.write(composite)
            except Exception as exc:
                print(f"[run_fusion] render failed at frame {frame_idx}: {exc!r}")

    if writer is not None:
        writer.release()
        print(f"\n[run_fusion] Video saved → {args.output}")

    print("[run_fusion] Done.")


if __name__ == "__main__":
    main()
