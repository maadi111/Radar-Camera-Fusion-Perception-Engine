"""
scripts/run_radar.py

Demo: print synthetic FMCW-radar detections to stdout.

Usage
-----
    python scripts/run_radar.py
    python scripts/run_radar.py --n-steps 30 --fps 10
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from perception.radar.synthetic import SyntheticRadarSource


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run radar-only pipeline demo.")
    p.add_argument("--n-steps", type=int, default=20, help="Number of timesteps")
    p.add_argument("--fps", type=float, default=10.0, help="Simulation frames per second")
    p.add_argument("--n-targets", type=int, default=3, help="Number of synthetic targets")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    dt = 1.0 / args.fps

    radar = SyntheticRadarSource(n_targets=args.n_targets)

    print(f"[run_radar] Synthetic radar  |  targets={args.n_targets}  "
          f"steps={args.n_steps}  fps={args.fps}")
    print(f"{'Time':>8}  {'Range(m)':>10}  {'Azimuth°':>10}  "
          f"{'RadVel(m/s)':>12}  {'SNR(dB)':>8}")
    print("-" * 60)

    for step in range(args.n_steps):
        timestamp = step * dt
        detections = radar.get_detections(timestamp=timestamp)
        for det in detections:
            print(
                f"{timestamp:8.3f}  "
                f"{det.range:10.2f}  "
                f"{det.azimuth_deg:10.2f}  "
                f"{det.radial_velocity:12.3f}  "
                f"{det.snr:8.1f}"
            )

    print("[run_radar] Done.")


if __name__ == "__main__":
    main()
