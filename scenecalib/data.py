"""PASCAL VOC2007 access, the frozen SceneCalib-VOC v1 definition and the released run records."""
from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

#: Repository root; override with the ``SCENECALIB_ROOT`` environment variable.
REPO_ROOT = Path(os.environ.get("SCENECALIB_ROOT", Path(__file__).resolve().parents[1]))
#: Frozen benchmark definition: splits and reference statistics (FP32 metrics, probe, tuning).
BENCHMARK_FILE = REPO_ROOT / "benchmark" / "scenecalib_voc_v1.json"
#: The run records of the v1 release, one JSON object per line.
RELEASED_RUNS = REPO_ROOT / "results" / "runs.jsonl"
DEFAULT_VOC = REPO_ROOT / "data" / "VOCdevkit" / "VOC2007"

VOC_CLASSES = ("aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow",
               "diningtable", "dog", "horse", "motorbike", "person", "pottedplant", "sheep", "sofa",
               "train", "tvmonitor")
PERSON = VOC_CLASSES.index("person")
SPLIT_SIZES = {"pool": 400, "dev": 200, "test": 200}
SPLIT_SEED = 2024


class VOC:
    """Minimal reader for a VOC2007 directory with ``Annotations/`` and ``JPEGImages/``."""

    def __init__(self, root: str | os.PathLike = DEFAULT_VOC):
        self.root = Path(root)
        self._ann: dict[str, dict] = {}

    def available(self) -> bool:
        return (self.root / "Annotations").is_dir() and (self.root / "JPEGImages").is_dir()

    def ids(self) -> list[str]:
        return sorted(p.stem for p in (self.root / "Annotations").glob("*.xml"))

    def image(self, image_id: str) -> np.ndarray:
        img = cv2.imread(str(self.root / "JPEGImages" / f"{image_id}.jpg"))
        if img is None:
            raise FileNotFoundError(f"{image_id}.jpg not found under {self.root} (see scripts/download_data.sh)")
        return img

    def annotation(self, image_id: str) -> dict:
        """Boxes in the VOC pixel convention (x1, y1 shifted by -1), labels, difficult and truncated flags."""
        if image_id in self._ann:
            return self._ann[image_id]
        root = ET.parse(self.root / "Annotations" / f"{image_id}.xml").getroot()
        size = root.find("size")
        w, h = int(size.find("width").text), int(size.find("height").text)
        boxes, labels, difficult, truncated = [], [], [], []
        for obj in root.findall("object"):
            bb = obj.find("bndbox")
            b = [float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")]
            b[0] -= 1
            b[1] -= 1
            boxes.append(b)
            labels.append(VOC_CLASSES.index(obj.find("name").text.strip()))
            d, t = obj.find("difficult"), obj.find("truncated")
            difficult.append(int(d.text) if d is not None else 0)
            truncated.append(int(t.text) if t is not None else 0)
        ann = {"id": image_id, "w": w, "h": h, "boxes": np.array(boxes, np.float32).reshape(-1, 4),
               "labels": np.array(labels, np.int64), "difficult": np.array(difficult, bool),
               "truncated": np.array(truncated, bool)}
        self._ann[image_id] = ann
        return ann


# ------------------------------------------------------------------------------------------ benchmark definition
def make_splits(ids, seed: int = SPLIT_SEED, sizes: dict | None = None) -> dict[str, list[str]]:
    """Source-frame-disjoint splits: sorted ids permuted with ``numpy.random.default_rng(seed)``."""
    sizes = sizes or SPLIT_SIZES
    ids = sorted(ids)
    perm = np.random.default_rng(seed).permutation(len(ids))
    ids = [ids[i] for i in perm]
    a, b = sizes["pool"], sizes["pool"] + sizes["dev"]
    return {"pool": ids[:a], "dev": ids[a:b], "test": ids[b:b + sizes["test"]]}


def load_benchmark(path: str | os.PathLike = BENCHMARK_FILE) -> dict:
    return json.loads(Path(path).read_text())


def load_splits(path: str | os.PathLike = BENCHMARK_FILE) -> dict[str, list[str]]:
    splits = load_benchmark(path)["splits"]
    return {k: list(splits[k]) for k in ("pool", "dev", "test")}


def load_reference(section: str, model: str, path: str | os.PathLike = BENCHMARK_FILE):
    """A frozen reference statistic: ``section`` is "fp32_test", "probe" or "tune"; None when absent."""
    return load_benchmark(path).get(section, {}).get(model)


def write_splits(voc: VOC, path: str | os.PathLike = BENCHMARK_FILE, seed: int = SPLIT_SEED) -> dict:
    """(Re)write the ``splits`` section of the benchmark file from a local VOC2007 copy."""
    path = Path(path)
    doc = load_benchmark(path) if path.exists() else {"benchmark": "SceneCalib-VOC", "version": "1.0"}
    ids = voc.ids()
    doc["splits"] = {"source": "PASCAL VOC2007 test", "n_source_images": len(ids), "seed": seed,
                     "rule": "sorted image ids permuted with numpy.random.default_rng(seed); "
                             "first 400 -> pool, next 200 -> dev, next 200 -> test",
                     **make_splits(ids, seed)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=1) + "\n")
    return doc["splits"]


# ------------------------------------------------------------------------------------------ run records
def run_id(record: dict) -> str:
    return f"{record['model']}_{record['method']}_{record['calib']}_N{record['N']}_s{record['seed']}"


def load_runs(*sources) -> list[dict]:
    """Run records from JSON-lines files, JSON files or directories of JSON files.

    Every record receives an ``id`` (the file name of a JSON record, otherwise model_method_calib_N_seed);
    a later source overrides an earlier record with the same id.
    """
    records: dict[str, dict] = {}
    for source in sources or (RELEASED_RUNS,):
        path = Path(source)
        files = sorted(path.glob("*.jsonl")) + sorted(path.glob("*.json")) if path.is_dir() else [path]
        for file in files:
            lines = file.read_text().splitlines() if file.suffix == ".jsonl" else [file.read_text()]
            for line in lines:
                if not line.strip():
                    continue
                record = json.loads(line)
                if isinstance(record, dict) and "metrics" in record and "items" in record:
                    record.setdefault("id", file.stem if file.suffix == ".json" else run_id(record))
                    records[record["id"]] = record
    return list(records.values())
