"""
scripts/run_camera.py

Demo: camera-only perception pipeline over a saved video file or a stream
of synthetic frames.  Prints persistent-ID detections to stdout.

Usage
-----
    python scripts/run_camera.py --source 0           # webcam
    python scripts/run_camera.py --source video.mp4   # file
    python scripts/run_camera.py --source synthetic   # built-in scene
"""

from __future__ import annotations

import argparse
import sys
import os
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

# Camera detector (SyntheticDetector used when ultralytics unavailable)
from perception.camera.detector import SyntheticDetector


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run camera-only pipeline demo.")
    p.add_argument("--source", default="synthetic", help="Video path, camera index, or 'synthetic'")
    p.add_argument("--n-frames", type=int, default=50, help="Number of frames to process")
    p.add_argument("--fps", type=float, default=10.0, help="Simulation FPS for synthetic source")
    p.add_argument("--show", action="store_true", help="Display frames via cv2.imshow")
    return p.parse_args()


def _make_synthetic_frame(frame_idx: int, height: int = 480, width: int = 640) -> np.ndarray:
    """Generate a simple synthetic BGR frame with a moving rectangle."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:] = (20, 20, 20)
    # Simulate a car moving left→right
    x = int((frame_idx * 8) % width)
    cv2 = _try_import_cv2()
    if cv2 is not None:
        cv2.rectangle(frame, (x, 180), (x + 80, 260), (80, 160, 255), -1)
        cv2.putText(frame, f"Frame {frame_idx}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
    return frame


def _try_import_cv2():
    try:
        import cv2
        return cv2
    except ImportError:
        return None


def main() -> None:
    args = _parse_args()
    cv2 = _try_import_cv2()

    detector = SyntheticDetector()
    dt = 1.0 / args.fps

    print(f"[run_camera] Starting camera pipeline (source={args.source}, "
          f"n_frames={args.n_frames})")

    cap = None
    use_video = False

    if args.source != "synthetic":
        if cv2 is None:
            print("[run_camera] cv2 not available; falling back to synthetic.")
        else:
            src = int(args.source) if args.source.isdigit() else args.source
            cap = cv2.VideoCapture(src)
            if cap.isOpened():
                use_video = True
            else:
                print(f"[run_camera] Could not open source '{args.source}'. "
                      "Using synthetic.")
                cap = None

    for frame_idx in range(args.n_frames):
        timestamp = frame_idx * dt

        # Acquire frame
        if use_video and cap is not None:
            ret, frame = cap.read()
            if not ret:
                print("[run_camera] End of video.")
                break
        else:
            frame = _make_synthetic_frame(frame_idx)

        # Detect
        detections = detector.detect(frame, timestamp=timestamp)

        for det in detections:
            bbox_str = "[" + ", ".join(f"{v:.0f}" for v in det.bbox) + "]"
            print(
                f"Timestamp {timestamp:6.2f}  "
                f"Car #{det.track_id}  "
                f"bbox={bbox_str}  "
                f"conf={det.confidence:.2f}"
            )

        # Optional display
        if args.show and cv2 is not None:
            from visualization.camera_view import draw_on_frame
            annotated = draw_on_frame(frame, detections)
            cv2.imshow("Camera Pipeline", annotated)
            if cv2.waitKey(int(1000 / args.fps)) & 0xFF == ord("q"):
                break

    if cap is not None:
        cap.release()
    if args.show and cv2 is not None:
        cv2.destroyAllWindows()

    print("[run_camera] Done.")


if __name__ == "__main__":
    main()
