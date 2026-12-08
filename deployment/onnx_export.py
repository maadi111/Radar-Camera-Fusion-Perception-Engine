"""
deployment/onnx_export.py

Export the YOLO-based camera detector to ONNX (and optionally TensorRT)
for deployment on NVIDIA Jetson Orin or similar edge devices.

Heavy dependencies (ultralytics, onnx, tensorrt) are NOT imported at module
level — everything is guarded with try/except so the rest of the pipeline
continues to work without them.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional


def export_to_onnx(
    model_cfg: Dict[str, Any],
    weights_path: str,
    output_dir: str = "deployment/exported",
    opset: int = 17,
    imgsz: int = 640,
    simplify: bool = True,
    half: bool = False,
) -> Optional[str]:
    """
    Export a YOLO model to ONNX format using the ultralytics API.

    Parameters
    ----------
    model_cfg    : dict with at least {'model_type': 'yolov8n'} (unused if
                   weights_path already points to a .pt file)
    weights_path : path to the YOLOv8 .pt weights file
    output_dir   : directory where the .onnx file will be saved
    opset        : ONNX opset version (17 recommended for TensorRT 8.6+)
    imgsz        : input image size (square)
    simplify     : run onnx-simplifier after export
    half         : export FP16 weights (requires CUDA)

    Returns
    -------
    Path to the exported .onnx file, or None on failure.

    Deployment Notes – NVIDIA Jetson Orin
    --------------------------------------
    1. Install JetPack 6.x (ships with TensorRT 8.6+, CUDA 12.2, cuDNN 8.9).
    2. Install ultralytics on the Jetson:
           pip install ultralytics
    3. Export on host (x86) or directly on Jetson:
           python -c "from deployment.onnx_export import export_to_onnx; ..."
    4. Convert ONNX → TensorRT engine on the Jetson:
           trtexec --onnx=model.onnx --saveEngine=model.engine \\
                   --fp16 --workspace=4096
    5. Run inference:
           from ultralytics import YOLO
           model = YOLO('model.engine', task='detect')
           results = model(frame)
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        print(
            "[onnx_export] ultralytics is not installed.\n"
            "  Install with:  pip install ultralytics\n"
            "  Then re-run this function."
        )
        return None

    weights_path = str(weights_path)
    if not os.path.isfile(weights_path):
        print(f"[onnx_export] Weights file not found: {weights_path}")
        return None

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    try:
        model = YOLO(weights_path)
        onnx_path = model.export(
            format="onnx",
            imgsz=imgsz,
            opset=opset,
            simplify=simplify,
            half=half,
            dynamic=False,
        )
        # Move to output_dir if needed
        onnx_path = str(onnx_path)
        target = os.path.join(output_dir, os.path.basename(onnx_path))
        if os.path.abspath(onnx_path) != os.path.abspath(target):
            import shutil
            shutil.move(onnx_path, target)
            onnx_path = target

        print(f"[onnx_export] Exported to: {onnx_path}")
        print(
            "[onnx_export] Next steps on NVIDIA Jetson Orin:\n"
            f"  trtexec --onnx={onnx_path} "
            f"--saveEngine={onnx_path.replace('.onnx','.engine')} "
            f"--fp16 --workspace=4096"
        )
        return onnx_path

    except Exception as exc:
        print(f"[onnx_export] Export failed: {exc}")
        return None
