"""Export Ultralytics YOLOv8n to ONNX with the settings of SceneCalib-VOC v1.

The Ultralytics package (AGPL-3.0) is not a dependency of SceneCalib; install it separately:

    pip install ultralytics
    python scripts/export_yolov8n.py

Settings: static 416 x 416 input, opset 13, graph simplification. Range signatures depend on the
exact exported graph, so the signature-based selections of the release (AC and the SBC family)
replay bit-exactly with an identical export; the random-family selections and every INT8
evaluation follow the protocol for any faithful export.
"""
from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    from ultralytics import YOLO

    target = ROOT / "models" / "yolov8n.onnx"
    target.parent.mkdir(exist_ok=True)
    exported = Path(YOLO("yolov8n.pt").export(format="onnx", imgsz=416, opset=13, simplify=True, dynamic=False))
    shutil.move(str(exported), target)
    print(f"wrote {target}")


if __name__ == "__main__":
    main()
