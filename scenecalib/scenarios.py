"""Scenario suite of SceneCalib-VOC v1: deterministic, physically motivated image degradations.

Every rendering is a pure function of ``(image, image_id, condition)``. The random stream is
seeded with ``CRC32("{image_id}|{condition}")``, so any benchmark frame can be re-rendered
bit-exactly from the original image on any machine.

A *condition* is ``"clean"``, a single degradation ``"<kind>@<severity>"`` (severity 1-5) or a
compound ``"<kind>@<s>+<kind>@<s>"`` whose components are applied left to right.
"""
from __future__ import annotations

import zlib

import cv2
import numpy as np

#: Severity parameters; index 0..4 corresponds to severity 1..5.
SEVERITY: dict[str, list] = {
    "lowlight": [(0.45, 5e-4, 5e-4), (0.28, 1e-3, 1e-3), (0.15, 2e-3, 1.5e-3), (0.08, 3e-3, 2e-3),
                 (0.045, 4e-3, 2.5e-3)],
    "fog": [0.30, 0.55, 0.85, 1.25, 1.80],
    "motion": [5, 9, 13, 19, 27],
    "noise": [0.03, 0.05, 0.08, 0.11, 0.15],
    "contrast": [0.60, 0.45, 0.32, 0.22, 0.14],
    "jpeg": [35, 22, 14, 9, 6],
    "defocus": [2, 3, 4, 6, 8],
    "impulse": [0.01, 0.025, 0.045, 0.07, 0.10],
    "overexp": [(1.3, 0.05), (1.5, 0.10), (1.8, 0.15), (2.1, 0.20), (2.5, 0.25)],
}

#: Physical model and parameter of every degradation type (used by docs, reports and the CLI).
DEGRADATIONS: dict[str, dict[str, str]] = {
    "lowlight": {"code": "LL", "name": "Low light",
                 "model": "exposure scaling in linear intensity with Poisson-Gaussian sensor noise",
                 "param": "exposure (shot, read noise)"},
    "fog": {"code": "FG", "name": "Fog",
            "model": "atmospheric scattering, smooth random transmission field with a depth prior",
            "param": "extinction coefficient"},
    "motion": {"code": "MB", "name": "Motion blur", "model": "linear kernel with random orientation",
               "param": "kernel length (px)"},
    "noise": {"code": "GN", "name": "Gaussian noise", "model": "additive white Gaussian noise",
              "param": "sigma on [0, 1]"},
    "contrast": {"code": "LC", "name": "Low contrast", "model": "intensity scaling around the frame mean",
                 "param": "contrast scale"},
    "jpeg": {"code": "JP", "name": "JPEG", "model": "lossy JPEG re-encoding", "param": "quality"},
    "defocus": {"code": "DF", "name": "Defocus blur", "model": "disk point-spread function",
                "param": "disk radius (px)"},
    "impulse": {"code": "IP", "name": "Impulse noise", "model": "salt-and-pepper corruption",
                "param": "corrupted fraction"},
    "overexp": {"code": "OE", "name": "Over-exposure", "model": "gain and offset followed by clipping",
                "param": "gain, offset"},
}

SEEN = ("lowlight", "fog", "motion", "noise", "contrast")
HELDOUT_TYPES = ("jpeg", "defocus", "impulse", "overexp")

#: Scenarios available to calibration-set selectors (candidate pool and development split).
CALIBRATION_CONDITIONS: tuple[str, ...] = ("clean",) + tuple(f"{k}@3" for k in SEEN)

#: The 15 test conditions of SceneCalib-VOC v1.
TEST_CONDITIONS: tuple[str, ...] = (
    ("clean",)
    + tuple(f"{k}@3" for k in SEEN)
    + ("lowlight@5", "motion@5", "noise@5")
    + tuple(f"{k}@3" for k in HELDOUT_TYPES)
    + ("motion@2+lowlight@3", "fog@3+noise@2")
)

GROUPS = ("clean", "seen", "heldout_sev", "heldout_type", "combo")
GROUP_LABEL = {"clean": "Clean", "seen": "Seen (sev. 3)", "heldout_sev": "Held-out severity",
               "heldout_type": "Held-out type", "combo": "Compound"}


def parse_condition(condition: str) -> list[tuple[str, int]]:
    """``"motion@2+lowlight@3"`` -> ``[("motion", 2), ("lowlight", 3)]``; ``"clean"`` -> ``[]``."""
    if condition == "clean":
        return []
    steps = []
    for part in condition.split("+"):
        kind, _, sev = part.partition("@")
        if kind not in SEVERITY or not sev.isdigit() or not 1 <= int(sev) <= 5:
            raise ValueError(f"unknown condition component {part!r}")
        steps.append((kind, int(sev)))
    return steps


def condition_group(condition: str) -> str:
    steps = parse_condition(condition)
    if not steps:
        return "clean"
    if len(steps) > 1:
        return "combo"
    kind, sev = steps[0]
    if kind in HELDOUT_TYPES:
        return "heldout_type"
    return "seen" if sev == 3 else "heldout_sev"


CONDITION_GROUP = {c: condition_group(c) for c in TEST_CONDITIONS}


def condition_code(condition: str) -> str:
    """Short code used in tables and figures, e.g. ``"fog@3+noise@2"`` -> ``"FG3+GN2"``."""
    if condition == "clean":
        return "CL"
    return "+".join(f"{DEGRADATIONS[k]['code']}{s}" for k, s in parse_condition(condition))


def _rng(image_id: str, condition: str) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(f"{image_id}|{condition}".encode()))


def _apply(x: np.ndarray, kind: str, sev: int, rng: np.random.Generator) -> np.ndarray:
    """One degradation on a float32 image in [0, 1] (channel order is preserved)."""
    p = SEVERITY[kind][sev - 1]
    h, w = x.shape[:2]
    if kind == "lowlight":
        exposure, shot, read = p
        lin = np.power(x, 2.2) * exposure
        lin = lin + rng.standard_normal(x.shape).astype(np.float32) * np.sqrt(shot * lin + read * read)
        return np.power(np.clip(lin, 0, 1), 1 / 2.2)
    if kind == "fog":
        field = rng.random((6, 6)).astype(np.float32)
        field = cv2.resize(field, (w, h), interpolation=cv2.INTER_CUBIC)
        field = (field - field.min()) / (field.max() - field.min() + 1e-6)
        depth = 0.4 + 0.6 * (1 - np.linspace(0, 1, h, dtype=np.float32))[:, None] + 0.4 * field
        t = np.exp(-p * depth)[..., None]
        airlight = 0.85 + 0.05 * rng.random()
        return x * t + airlight * (1 - t)
    if kind == "motion":
        k = np.zeros((p, p), np.float32)
        k[p // 2, :] = 1
        rot = cv2.getRotationMatrix2D((p / 2 - 0.5, p / 2 - 0.5), float(rng.uniform(0, 180)), 1.0)
        k = cv2.warpAffine(k, rot, (p, p))
        k /= k.sum()
        return cv2.filter2D(x, -1, k, borderType=cv2.BORDER_REFLECT)
    if kind == "noise":
        return x + rng.standard_normal(x.shape).astype(np.float32) * p
    if kind == "contrast":
        mean = x.mean()
        return (x - mean) * p + mean
    if kind == "jpeg":
        _, buf = cv2.imencode(".jpg", (np.clip(x, 0, 1) * 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, p])
        return cv2.imdecode(buf, cv2.IMREAD_COLOR).astype(np.float32) / 255
    if kind == "defocus":
        yy, xx = np.mgrid[-p:p + 1, -p:p + 1]
        k = ((xx ** 2 + yy ** 2) <= p * p).astype(np.float32)
        k /= k.sum()
        return cv2.filter2D(x, -1, k, borderType=cv2.BORDER_REFLECT)
    if kind == "impulse":
        u = rng.random(x.shape)
        y = x.copy()
        y[u < p / 2] = 0.0
        y[u > 1 - p / 2] = 1.0
        return y
    if kind == "overexp":
        gain, offset = p
        return x * gain + offset
    raise ValueError(kind)


def degrade(img: np.ndarray, image_id: str, condition: str) -> np.ndarray:
    """Render ``condition`` on a uint8 image. Deterministic in ``(image_id, condition)``."""
    steps = parse_condition(condition)
    if not steps:
        return img
    rng = _rng(image_id, condition)
    x = img.astype(np.float32) / 255
    for kind, sev in steps:
        x = np.clip(_apply(x, kind, sev, rng), 0, 1)
    return (x * 255 + 0.5).astype(np.uint8)
