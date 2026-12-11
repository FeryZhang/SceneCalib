"""Scenario suite, detection metrics and detector decoding. No data download is required."""
from collections import Counter

import cv2
import numpy as np
import pytest

from scenecalib import scenarios as S
from scenecalib.detectors import DETECTORS, decode, letterbox
from scenecalib.metrics import box_iou, evaluate, pseudo_map


def _image(seed=0, h=96, w=128):
    rng = np.random.default_rng(seed)
    return cv2.GaussianBlur((rng.random((h, w, 3)) * 255).astype(np.uint8), (0, 0), 2)


def _annotation(boxes, labels, w=100, h=100):
    boxes = np.array(boxes, np.float32).reshape(-1, 4)
    n = len(boxes)
    return {"id": "x", "w": w, "h": h, "boxes": boxes, "labels": np.array(labels, np.int64),
            "difficult": np.zeros(n, bool), "truncated": np.zeros(n, bool)}


# ------------------------------------------------------------------------------------------ scenario suite
def test_suite_definition():
    assert len(S.TEST_CONDITIONS) == 15 and len(set(S.TEST_CONDITIONS)) == 15
    assert Counter(S.CONDITION_GROUP.values()) == {"clean": 1, "seen": 5, "heldout_sev": 3, "heldout_type": 4,
                                                   "combo": 2}
    assert S.CALIBRATION_CONDITIONS == ("clean", "lowlight@3", "fog@3", "motion@3", "noise@3", "contrast@3")
    held_out = {c for c, g in S.CONDITION_GROUP.items() if g not in ("clean", "seen")}
    assert not held_out & set(S.CALIBRATION_CONDITIONS)


@pytest.mark.parametrize("condition", S.TEST_CONDITIONS)
def test_rendering_is_deterministic(condition):
    img = _image()
    a, b = S.degrade(img, "000123", condition), S.degrade(img, "000123", condition)
    assert a.dtype == np.uint8 and a.shape == img.shape and np.array_equal(a, b)


def test_random_stream_depends_on_frame_and_condition():
    img = _image()
    assert not np.array_equal(S.degrade(img, "000001", "noise@3"), S.degrade(img, "000002", "noise@3"))
    assert not np.array_equal(S.degrade(img, "000001", "noise@3"), S.degrade(img, "000001", "noise@4"))


def _gradient_energy(x):
    return np.abs(np.diff(x, axis=1)).mean()


@pytest.mark.parametrize("kind, statistic, direction", [("contrast", np.std, -1), ("lowlight", np.mean, -1),
                                                        ("noise", _gradient_energy, 1)])
def test_severity_is_monotone(kind, statistic, direction):
    img = _image()
    values = [statistic(S.degrade(img, "x", f"{kind}@{s}").astype(np.float32)) for s in range(1, 6)]
    assert all(direction * (b - a) > 0 for a, b in zip(values, values[1:]))


def test_condition_codes_and_parsing():
    assert S.condition_code("fog@3+noise@2") == "FG3+GN2" and S.condition_code("clean") == "CL"
    assert S.parse_condition("motion@2+lowlight@3") == [("motion", 2), ("lowlight", 3)]
    with pytest.raises(ValueError):
        S.parse_condition("rain@3")


# ------------------------------------------------------------------------------------------ metrics
def test_box_iou():
    b = np.array([[0, 0, 9, 9], [5, 5, 14, 14]], np.float32)
    iou = box_iou(b, b)
    assert np.allclose(np.diag(iou), 1) and 0 < iou[0, 1] < 1


def test_perfect_detections_score_one():
    anns = [_annotation([[10, 10, 50, 50]], [14]), _annotation([[20, 30, 60, 90], [0, 0, 20, 20]], [6, 14])]
    preds = [(a["boxes"].copy(), np.full(len(a["labels"]), 0.9, np.float32), a["labels"].copy()) for a in anns]
    m = evaluate(preds, anns)
    assert m["map50"] == pytest.approx(1.0) and m["map5095"] == pytest.approx(1.0)
    assert m["rec_person"] == pytest.approx(1.0) and m["n_person"] == 2


def test_higher_scored_false_positive_halves_ap():
    anns = [_annotation([[10, 10, 50, 50]], [14])]
    preds = [(np.array([[60, 60, 90, 90], [10, 10, 50, 50]], np.float32), np.array([0.95, 0.5], np.float32),
              np.array([14, 14]))]
    assert evaluate(preds, anns)["map50"] == pytest.approx(0.5)


def test_pseudo_map_of_identical_outputs_is_one():
    p = [(np.array([[0, 0, 10, 10]], np.float32), np.array([0.9], np.float32), np.array([3]))]
    assert pseudo_map(p, p) == pytest.approx(1.0)


# ------------------------------------------------------------------------------------------ detectors
def test_letterbox_geometry():
    img = np.full((375, 500, 3), 200, np.uint8)
    canvas, (r, px, py) = letterbox(img, DETECTORS["yolov8n"])
    assert canvas.shape == (416, 416, 3) and r == pytest.approx(416 / 500) and (px, py) == (0, 52)
    canvas, (_, px, py) = letterbox(img, DETECTORS["yolox_tiny"])
    assert (px, py) == (0, 0) and (canvas[-1] == 114).all()


def test_decode_yolox_grid_and_stride():
    raw = np.zeros((1, 3549, 85), np.float32)
    j = 5 * 52 + 10                                   # stride-8 cell (x=10, y=5)
    raw[0, j, :4] = [0.5, 0.5, np.log(4), np.log(4)]
    raw[0, j, 4], raw[0, j, 5] = 0.9, 0.8             # objectness, COCO person
    boxes, scores, labels = decode(raw, (0.5, 0, 0), DETECTORS["yolox_tiny"])
    assert labels.tolist() == [14] and scores[0] == pytest.approx(0.72)
    assert np.allclose(boxes[0], [136, 56, 200, 120])


def test_decode_yolov8_centred_letterbox():
    raw = np.zeros((1, 84, 3549), np.float32)
    raw[0, :4, 100] = [208, 208, 64, 32]
    raw[0, 4 + 2, 100] = 0.9                          # COCO car
    boxes, scores, labels = decode(raw, (1.0, 0, 52), DETECTORS["yolov8n"])
    assert labels.tolist() == [6] and scores[0] == pytest.approx(0.9)
    assert np.allclose(boxes[0], [176, 140, 240, 172])
