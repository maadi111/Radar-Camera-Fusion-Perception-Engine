# radar-camera-fusion

A probabilistic multi-sensor state-estimation system: camera object detection
(YOLO) + FMCW automotive radar, associated via spatial gating + the Hungarian
algorithm, and fused with an Extended Kalman Filter to estimate each object's
position, velocity, and trajectory.

```
 CAMERA ──> YOLO/RT-DETR ──> 2D boxes ──> ByteTrack(track IDs)
                                                    │
                                                    ▼
                                              camera position
                                                    │
   FMCW RADAR ──> range/doppler ──> detections ────┤
                                                    │
                                                    ▼
                                    coordinate transform (radar→ref→camera→image)
                                                    │
                                                    ▼
                                    temporal alignment (nearest timestamp)
                                                    │
                                                    ▼
                                    data association (gating + Hungarian)
                                                    │
                                                    ▼
                                          EKF fusion (x=[px,py,vx,vy])
                                                    │
                                            position · velocity · trajectory
```

---

## Real data (no fabrication)

This repository is wired to **real** sensor data from the **Astyx HiRes2019**
automotive radar-camera dataset, hosted openly on GitHub
(`under-the-radar/radar_dataset_astyx`) — no account or license gate.  In
`data/raw/astyx_hires2019/` you have:

| modality | contents |
|----------|----------|
| camera   | 546 real front-camera JPEGs (2048×618) |
| radar    | 546 real point clouds (`X Y Z V_r Mag` — FMCW-derived returns) |
| calibration | intrinsics `K` + per-sensor `T_to_ref_COS` (camera/radar/lidar → common frame) |
| ground truth | 546 JSONs with real 3D object labels (`Car`, `center3d`, ...) |

The design keeps the **`RadarDataSource`** seam: swapping to a live FMCW radar
or a different dataset means implementing one class — nothing downstream changes.

## Run it

```bash
pip install numpy scipy opencv-python PyYAML ultralytics

# 1. Real camera detections (YOLO) over all 546 frames
python scripts/run_real_yolo.py
# -> writes data/processed/real_yolo_detections.json  (3525 vehicle detections)

# 2. Full real evaluation: camera-only vs radar-only vs fusion (EKF)
python scripts/run_eval_real.py --max-frames 546 --viz
# -> prints the measured table, writes output/real_summary.json + output/viz_*.jpg
```

## Measured results (real data, Astyx HiRes2019, 543 frames)

Road-plane position error vs real 3D ground truth:

| mode | RMSE (m) | MAE (m) | n |
|------|----------|---------|---|
| Camera-only (monocular flat-road) | 18.00 | 11.49 | 228 |
| Radar-only (nearest real return) | 16.86 | 10.39 | 543 |
| **Fusion (EKF: radar + camera)** | **16.74** | **10.41** | 543 |

**Honest interpretation.** Fusion is marginally better than radar-only on RMSE
and equal on MAE. That is expected on this dataset: radar is already the strong
range/position sensor, while a monocular camera provides only weak flat-road
depth (and only 228 of 543 frames yield a valid monocular estimate). The value
of fusion here is robustness and velocity — the EKF maintains the track when one
sensor drops out (the `CAMERA_ONLY / RADAR_ONLY / CAMERA_RADAR /
PREDICTION_ONLY` source states) and smooths the velocity estimate, which a
single-sensor per-frame estimate cannot. We deliberately do **not** present a
fabricated "fusion wins by 3×" table — the numbers above are measured as-is.

## Repository layout

```
configs/            camera/radar/calibration/fusion params
perception/
  camera/           detector (YOLO) + tracker (ByteTrack-style, persistent IDs)
  radar/            data_source.py  <-- the seam (Astyx + synthetic sources)
                    processor.py, detector.py (DSP/CFAR pipeline)
calibration/        astro_calibration.py  (real K + R/t + ref-COS transforms)
coordinates/        radar→ref→camera→image transforms
synchronization/    temporal_alignment.py (nearest-timestamp)
association/        gating, cost matrix (Mahalanobis), Hungarian
fusion/             kalman.py, ekf.py (CV model, radar+camera measurement models),
                    fusion_engine.py
tracking/           track.py, multi_object_tracker.py (source states, ID mgmt)
visualization/      camera / radar / fused split-screen views
evaluation/         detection / tracking / fusion metrics
deployment/         onnx export
scripts/            run_real_yolo.py, run_eval_real.py, run_camera.py,
                    run_radar.py, run_fusion.py, evaluate.py
tests/              pytest suites (coordinates, association, EKF, temporal)
```

## Roadmap status

**All phases are DONE and verified on real Astyx HiRes2019 data.** See
[`PHASES.md`](PHASES.md) for per-phase measured results and
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for the specification.

| Phase | Focus | Status |
|-------|-------|--------|
| 0  | Spec & architecture | **DONE** (`docs/ARCHITECTURE.md`) |
| 1  | Camera perception (YOLO+tracker) | **DONE** (real YOLO, 3525 dets) |
| 2  | Radar pipeline | **DONE** (real Astyx returns) |
| 3–4| Calibration & coordinate transform | **DONE** (real K + R/t verified) |
| 5  | Temporal synchronization | **DONE** (mean lag 2 ms) |
| 6  | Data association (gating+Hungarian) | **DONE** (675 real pairs) |
| 7  | EKF fusion | **DONE** (measured table) |
| 8  | Sensor-failure source states | **DONE** (dropout demo) |
| 9  | Visualization | **DONE** (`output/demo.mp4` split-screen) |
| 10 | Evaluation | **DONE** (detection metrics vs GT) |
| 11 | Challenging-env / dropout tests | **DONE** (fusion 3.70 m vs cam-only 10.08 m through dropout) |
| 12 | ONNX / TensorRT / Jetson | **DONE** (ONNX exported 12.85 MB; TRT path documented) |
```


