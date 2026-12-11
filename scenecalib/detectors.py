"""Detector specifications, letterbox pre-processing and output decoding (YOLOX and YOLOv8 ONNX)."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import onnxruntime as ort

IMGSZ = 416

#: COCO-80 index (YOLO order) -> VOC index for the 20 shared classes; other classes are dropped.
COCO2VOC = {4: 0, 1: 1, 14: 2, 8: 3, 39: 4, 5: 5, 2: 6, 15: 7, 56: 8, 19: 9, 60: 10, 16: 11,
            17: 12, 3: 13, 0: 14, 58: 15, 18: 16, 57: 17, 6: 18, 62: 19}
COCO_IDX = np.array(sorted(COCO2VOC))
VOC_OF = np.array([COCO2VOC[c] for c in COCO_IDX])


@dataclass(frozen=True)
class DetectorSpec:
    name: str
    filename: str
    rgb: bool        # channel order expected by the network
    scale: float     # input scaling: raw 0..255 (YOLOX) or 1/255 (YOLOv8)
    center: bool     # centred (YOLOv8) or top-left (YOLOX) letterbox
    decode: str      # "yolox" or "v8"
    nms_iou: float
    params_m: float
    source: str


DETECTORS = {
    "yolox_tiny": DetectorSpec("yolox_tiny", "yolox_tiny.onnx", False, 1.0, False, "yolox", 0.65, 5.06,
                               "Megvii YOLOX release 0.1.1rc0, official ONNX export (Apache-2.0)"),
    "yolov8n": DetectorSpec("yolov8n", "yolov8n.onnx", True, 1 / 255.0, True, "v8", 0.70, 3.2,
                            "Ultralytics YOLOv8n, exported by scripts/export_yolov8n.py (AGPL-3.0)"),
}


def _grids(size=IMGSZ, strides=(8, 16, 32)):
    grids, steps = [], []
    for s in strides:
        n = size // s
        yv, xv = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        grids.append(np.stack((xv, yv), 2).reshape(-1, 2))
        steps.append(np.full((n * n, 1), s))
    return np.concatenate(grids).astype(np.float32), np.concatenate(steps).astype(np.float32)


GRIDS, STRIDES = _grids()
EMPTY = (np.zeros((0, 4), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64))


def letterbox(img: np.ndarray, spec: DetectorSpec, size: int = IMGSZ):
    """Aspect-preserving resize onto a ``size`` x ``size`` canvas filled with 114; returns (canvas, (r, px, py))."""
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    out = np.full((size, size, 3), 114, np.uint8)
    px, py = ((size - nw) // 2, (size - nh) // 2) if spec.center else (0, 0)
    out[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, (r, px, py)


def to_tensor(canvas: np.ndarray, spec: DetectorSpec) -> np.ndarray:
    if spec.rgb:
        canvas = canvas[..., ::-1]
    x = canvas.transpose(2, 0, 1)[None].astype(np.float32)
    if spec.scale != 1.0:
        x *= spec.scale
    return np.ascontiguousarray(x)


def decode(out: np.ndarray, meta, spec: DetectorSpec, conf_thr=0.001, max_det=100, pre_nms=1000):
    """Raw network output -> (boxes x1y1x2y2 in source pixels, scores, VOC labels)."""
    r, px, py = meta
    if spec.decode == "yolox":
        p = out[0]
        cls = p[:, 5:][:, COCO_IDX]
        ci = cls.argmax(1)
        score = p[:, 4] * cls[np.arange(len(ci)), ci]
    else:
        p = out[0].T
        cls = p[:, 4:][:, COCO_IDX]
        ci = cls.argmax(1)
        score = cls[np.arange(len(ci)), ci]
    keep = np.nonzero(score > conf_thr)[0]
    if len(keep) == 0:
        return EMPTY
    if len(keep) > pre_nms:
        keep = keep[np.argsort(-score[keep])[:pre_nms]]
    if spec.decode == "yolox":
        xy = (p[keep, :2] + GRIDS[keep]) * STRIDES[keep]
        wh = np.exp(np.clip(p[keep, 2:4], -10, 10)) * STRIDES[keep]
    else:
        xy, wh = p[keep, :2], p[keep, 2:4]
    xywh = np.concatenate([xy - wh / 2, wh], 1)
    xywh[:, 0] -= px
    xywh[:, 1] -= py
    xywh /= r
    s, lab = score[keep], VOC_OF[ci[keep]]
    idx = cv2.dnn.NMSBoxesBatched(xywh.astype(np.float64), s.astype(np.float32), lab.astype(np.int32),
                                  conf_thr, spec.nms_iou)
    idx = np.array(idx, dtype=np.int64).reshape(-1)
    idx = idx[np.argsort(-s[idx])][:max_det]
    boxes = xywh[idx].copy()
    boxes[:, 2:] += boxes[:, :2]
    return boxes.astype(np.float32), s[idx].astype(np.float32), lab[idx].astype(np.int64)


def ort_session(path, threads: int = 1) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
