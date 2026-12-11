#!/usr/bin/env bash
# Download PASCAL VOC2007 test and the official YOLOX-Tiny ONNX release, verify their SHA-256
# digests and check the local VOC copy against the frozen SceneCalib-VOC v1 splits.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VOC_URL="${VOC_URL:-https://github.com/ultralytics/assets/releases/download/v0.0.0/VOCtest_06-Nov-2007.zip}"
VOC_SHA256="a5b13ab807f50802ac4651daac9d526d0236116be4b3e09626bfc35ca1338d9a"
YOLOX_URL="https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx"
YOLOX_SHA256="427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7"

sha_check() {  # sha_check <digest> <file>
  if command -v sha256sum >/dev/null 2>&1; then echo "$1  $2" | sha256sum --check --quiet
  else echo "$1  $2" | shasum -a 256 --check --quiet; fi
}

mkdir -p "$ROOT/data" "$ROOT/models"

if [ ! -d "$ROOT/data/VOCdevkit/VOC2007/Annotations" ]; then
  echo "Downloading PASCAL VOC2007 test (about 440 MB) ..."
  curl -L --fail --retry 3 -o "$ROOT/data/VOCtest_06-Nov-2007.zip" "$VOC_URL"
  sha_check "$VOC_SHA256" "$ROOT/data/VOCtest_06-Nov-2007.zip"
  unzip -q "$ROOT/data/VOCtest_06-Nov-2007.zip" -d "$ROOT/data"
  rm "$ROOT/data/VOCtest_06-Nov-2007.zip"
fi

if [ ! -f "$ROOT/models/yolox_tiny.onnx" ]; then
  echo "Downloading YOLOX-Tiny ONNX (about 20 MB) ..."
  curl -L --fail --retry 3 -o "$ROOT/models/yolox_tiny.onnx" "$YOLOX_URL"
fi
sha_check "$YOLOX_SHA256" "$ROOT/models/yolox_tiny.onnx"

scenecalib splits --data-root "$ROOT/data/VOCdevkit/VOC2007"
echo "Ready. YOLOv8n (optional): pip install ultralytics && python scripts/export_yolov8n.py"
