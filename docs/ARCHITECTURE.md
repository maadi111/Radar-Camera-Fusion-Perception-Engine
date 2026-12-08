# Phase 0 — Engineering Specification

A real-time multi-sensor perception pipeline: detects objects with a camera,
extracts range/velocity from FMCW radar, associates both modalities, and uses
an EKF to estimate each object's position, velocity, and trajectory.

## Per-object output contract

For every tracked object the system estimates:

| field              | symbol      | units | source                                  |
|--------------------|-------------|-------|-----------------------------------------|
| Object ID          | id          | –     | persistent track identity (EKF)         |
| Class              | class_id    | –     | YOLO (car/truck/bus)                    |
| Confidence         | conf        | 0–1   | YOLO score                              |
| Position           | (X, Y, Z)   | m     | EKF state x=[px,py,vx,vy] + ground plane|
| Velocity           | (Vx, Vy)    | m/s   | EKF state x[2:4]                        |
| Range              | r           | m     | sqrt(px²+py²)                           |
| Trajectory         | history     | m     | stored fused positions over time        |
| Predicted position | t+1s,t+2s   | m     | x + v·Δt                                |
| Track age          | age         | frames| # correction steps applied              |
| Sensor source      | state       | –     | CAMERA_ONLY / RADAR_ONLY / CAMERA_RADAR / PREDICTION_ONLY |

## Architecture (verified dataflow)

```
CAMERA ─> YOLO ─> 2D boxes ─> [monocular ground-plane depth]
   │                                             │
   ▼                                             ▼
FMCW RADAR ─> detections (r, az, vr) ─>  radar→ref COS transform
   │                                             │
   └────────────►  temporal alignment  ◄─────────┘
                     (nearest timestamp)
                          │
                          ▼
               data association (gating + Hungarian)
                          │
                          ▼
                EKF fusion  x = [px,py,vx,vy]
                          │
            position · velocity · trajectory · source state
```

## Real data (no fabrication)

Dataset: **Astyx HiRes2019** (openly hosted, `under-the-radar/radar_dataset_astyx`)
– 546 camera frames, 546 radar point clouds, 546 calibration, 546 3D GT.
Camera detections from real `yolov8n`. Ground truth has no cross-frame object
identity (object_id=-1), so identity is maintained by the tracker/EKF.

## Design seams

- `RadarDataSource` — swap dataset or live FMCW hardware by changing one class.
- `AstyxCalibration` — real K + T_to_ref_COS; P_cam = R·P_radar + t.
- `ConstantVelocityEKF` — radar (r, az) and camera (x, y) measurement models.
- `SourceStatus` — Phase 8 sensor-confidence states.

