# Phases

Status as of the last full run on the real Astyx HiRes2019 data (546 frames). All numbers are
reproduced by `python scripts/run_real_yolo.py && python scripts/run_eval_real.py`
(see `output/real_summary.json`).

| Phase | Focus | Status | Verified result |
|-------|-------|--------|-----------------|
| 0 | Requirements & architecture | done | `docs/ARCHITECTURE.md` |
| 1 | Camera perception (YOLO) | done | YOLOv8n, conf 0.25: 3,892 vehicle detections over 546 frames |
| 2 | Radar pipeline | done | 1,186,029 real returns loaded; DBSCAN clustering per frame |
| 3-4 | Calibration & coordinate transform | done | K + T_to_ref_COS; ground-ray round trip < 1e-4 m (tests) |
| 5 | Temporal synchronization | synthetic only | Astyx has no timestamps |
| 6 | Data association | done | Hungarian on bearing + range agreement; unit tests |
| 7 | EKF fusion | done | precision 0.51, recall 0.59, RMSE 1.92 m vs camera 2.42 m (see README) |
| 8 | Sensor-failure source states | synthetic only | needs a continuous stream |
| 9 | Visualization | synthetic demo | `scripts/run_fusion.py` writes a split-screen mp4 |
| 10 | Evaluation | done | per-frame protocol with Hungarian matching against labels |
| 11 | Dropout tests | not done | requires continuous data |
| 12 | Deployment | partial | ONNX export script; no TensorRT/Jetson measurements |

## Honest notes

* Radar-only has the best recall and position error but ~25 unverified clusters per frame;
  fusion trades some recall for a 3x precision gain.
* Detection recall is bounded by `yolov8n` at conf 0.25 (small / distant vehicles).
* Flat-road monocular range is unreliable on this data (ground height varies by about +/-0.8 m).
