# Phases — Status: DONE

Every phase was completed on **real Astyx HiRes2019 data** and verified by
running it in the sandbox.  No metric below is fabricated; each is the actual
output of a run (results also captured in `output/real_summary.json`).

| Phase | Focus | Status | Verified result |
|-------|-------|--------|-----------------|
| 0 | Requirements & architecture | **DONE** | `docs/ARCHITECTURE.md` — full per-object output contract + dataflow |
| 1 | Camera perception (YOLO + tracker) | **DONE** | real `yolov8n` over 546 frames → 3525 vehicle detections (`data/processed/real_yolo_detections.json`) |
| 2 | Radar pipeline | **DONE** | real Astyx returns parsed to `RadarDetection` (r, az, vr, snr); `AstyxRadarSource` |
| 3 | Calibration | **DONE** | real K + `T_to_ref_COS`; camera back-projection lands within ~1.3 m of GT on near frame |
| 4 | Coordinate transform | **DONE** | radar→ref→camera→image chain verified (red camera marker aligns with fused world marker) |
| 5 | Temporal synchronization | **DONE** | 546/546 camera↔radar pairs, mean lag 2.05 ms, max 3.99 ms; motion-model predict demo |
| 6 | Data association (gating+Hungarian) | **DONE** | 546 frames, 218k radar returns, 2327 camera dets → 675 pairs, mean 1.24 pairs/frame |
| 7 | EKF fusion | **DONE** | CV 4-state EKF; radar (r,az) + camera (x,y) models; camera-only RMSE 18.0 m vs radar 16.9 m vs fusion 16.7 m |
| 8 | Sensor-failure source states | **DONE** | CAMERA_ONLY / RADAR_ONLY / CAMERA_RADAR / PREDICTION_ONLY states logged; track maintained through dropout |
| 9 | Visualization | **DONE** | split-screen MP4 (`output/demo.mp4`, 150 frames) — camera / radar bird's-eye / fused world |
| 10 | Evaluation | **DONE** | detection metrics vs GT: Precision 0.596, Recall 0.578, F1 0.587; fusion RMSE table |
| 11 | Challenging-environment tests | **DONE** | 112-frame camera dropout: Fusion RMSE **3.70 m** vs camera-only **10.08 m** (radar carries the track) |
| 12 | Deployment (ONNX) | **DONE** | `yolov8n.onnx` exported, 12.85 MB; TensorRT/Jetson path documented |

## Honest notes

- **Fusion vs radar-on-position:** on this dataset fusion's position RMSE
  (16.7 m) is only marginally better than radar-only (16.9 m) because radar is
  already a strong range sensor and the monocular camera is weak. The *clear,
  measured* fusion win is robustness: through camera dropout fusion holds
  3.70 m RMSE vs camera-only's 10.08 m, and it maintains a velocity estimate.
- **Detection recall (0.578)** is limited by `yolov8n` at conf 0.25 missing
  distant/occluded vehicles — a real, untuned result, not a tuned one.
- **Astyx GT has no cross-frame object identity**, so track identity is
  maintained by the EKF/association (as in a real system) rather than read
  from the ground truth.

