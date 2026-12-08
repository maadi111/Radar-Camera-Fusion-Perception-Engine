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
                                    temporal alignment (live / synthetic streams)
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
pip install -r requirements.txt

sh scripts/fetch_astyx.sh                  # ~620 MB -> data/raw/astyx_hires2019
python scripts/run_real_yolo.py            # YOLOv8n over 546 frames -> data/processed/real_yolo_detections.json
python scripts/run_eval_real.py            # camera vs radar vs fusion -> output/real_summary.json

python scripts/run_fusion.py --mode synthetic   # synthetic end-to-end demo (split-screen mp4)
pytest                                          # 32 tests
```

## Measured results (real data, Astyx HiRes2019, 546 frames)

**Protocol.** Targets are the labelled vehicles (Car/Truck/Bus/Trailer) that fall inside the
camera image at 5-70 m — 2,522 targets.
Each mode produces a set of (x, y) estimates per frame; estimates are matched to targets with the
Hungarian algorithm under a 4 m gate. Precision = matched / estimates,
recall = matched / targets, position error is measured on matched pairs only.
Frames are scored independently (see *Data caveats*).

| mode | estimates | matched | precision | recall | RMSE (m) | median (m) | range bias (m) |
|------|----------:|--------:|----------:|-------:|---------:|-----------:|---------------:|
| Camera, flat-road foot-point | 917 | 185 | 0.20 | 0.07 | 2.74 | 2.78 | -0.74 |
| Camera, box-width range | 2,946 | 1,022 | 0.35 | 0.41 | 2.42 | 2.24 | -0.95 |
| Radar clusters (DBSCAN) | 13,754 | 2,345 | 0.17 | 0.93 | 1.75 | 1.59 | -1.02 |
| **Fusion (radar + camera, EKF)** | 2,946 | 1,499 | 0.51 | 0.59 | 1.92 | 1.69 | -1.20 |

RMSE by range bin (5–20 / 20–40 / 40–70 m): camera-width 2.4 / 2.5 / 2.4 · radar 1.5 / 1.7 / 1.9 · fusion 1.8 / 1.9 / 2.0.

**How to read this.**

* Radar alone localises best and has the highest recall, but it has no idea what a vehicle is:
  it emits ~25 clusters per frame (guard-rails, buildings, poles), so only 17 % of them are vehicles.
* Fusion keeps only radar clusters that a camera box confirms (bearing gate + range agreement with the
  box-width range cue, solved by Hungarian). Compared with radar alone it cuts false alarms about
  4.7× (13,754 → 2,946 estimates) and triples precision (0.17 → 0.51); compared with camera alone it
  improves precision, recall and position error (RMSE 2.42 → 1.92 m).
* The range bias is negative for every mode because radar returns and box foot-points sit on the
  *rear* of a vehicle while labels are box centres (~half a car length).
* Flat-road monocular range is poor here (recall 0.07): ground height under labelled vehicles varies by
  roughly ±0.8 m, so the flat-plane assumption breaks. The box-width cue is a stronger camera baseline,
  which is why both are reported.

### Data caveats

* **No timestamps, no continuity.** Astyx frames are snapshots: the median nearest-vehicle jump
  between consecutive frames is ~3.8 m (up to 26 m). Cross-frame tracking and timing statistics
  cannot be measured on this data, so the real-data evaluation is per frame. The EKF is used as a
  measurement-level fusion step (radar range/azimuth, then a bearing-only camera update).
* The temporal pieces (`synchronization/`, `MultiObjectTracker`, source-status dropout handling) are
  exercised only on the synthetic stream (`scripts/run_fusion.py`).
* Ground truth only contains labelled objects in camera view; radar clusters outside any label count
  as false alarms even when they are real (non-labelled) vehicles.

## Repository layout

```
association/        gating, cost matrix (Mahalanobis), Hungarian
calibration/        camera intrinsics, radar-camera extrinsics
coordinates/        radar -> reference -> camera -> image transforms
deployment/         ONNX export
evaluation/         detection / tracking / fusion metrics
fusion/             kalman.py, ekf.py (radar polar + camera position models), fusion_engine.py
perception/camera/  YOLO detector + ByteTrack-style tracker
perception/radar/   data_source.py (the seam), astyx.py (real data), synthetic.py, CFAR pipeline
synchronization/    nearest-timestamp alignment with motion propagation
tracking/           multi-object tracker with sensor-source states
visualization/      camera / radar / fused split-screen views
scripts/            fetch_astyx.sh, run_real_yolo.py, run_eval_real.py, run_fusion.py, ...
tests/              coordinates, association, EKF regression, Astyx loader
docs/ARCHITECTURE.md
```

The `RadarDataSource` seam is unchanged: swapping to a live FMCW radar means implementing one class
(`AstyxRadarSource` is the dataset example).

## Status

| Area | Status | Evidence |
|------|--------|----------|
| Camera perception (YOLOv8n) | working | 3,892 vehicle detections over 546 frames |
| Radar point-cloud loading + clustering | working | 1.19 M real returns, DBSCAN clusters |
| Calibration / coordinate chain | working | tests + projection of labelled vehicles into the image |
| Association (gating + Hungarian) | working | tests; used by the real-data fusion |
| EKF fusion | working | tests; radar innovation bug fixed (see below) |
| Real-data evaluation | working | table above, `output/real_summary.json` |
| Synthetic end-to-end demo | runs | smoke test only: synthetic camera and radar are not geometrically linked |
| Temporal tracking / dropout on real data | **not possible** | Astyx has no timestamps or continuity |
| ONNX / TensorRT | export script only | not benchmarked on a Jetson |

### Notable fixes in this revision

* Restored the package layout (files had been committed flat) and finished two truncated files
  (`association/hungarian.py`, `tests/test_association.py`).
* **EKF radar update used `H·x` as the predicted measurement**, which makes the predicted azimuth 0° for
  every target; it now uses the nonlinear `h(x)`. Before the fix, fused estimates landed a median 5 m
  away from the radar cluster they were fused with.
* `CostMatrixBuilder` accepts plain tuples; `RadarDetection.azimuth` is used consistently.
