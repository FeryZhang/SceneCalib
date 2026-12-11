"""Benchmark runner: render cache, FP32 references, range signatures, probe, selection and INT8 runs."""
from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

from .data import BENCHMARK_FILE, DEFAULT_VOC, REPO_ROOT, VOC, load_reference, load_splits
from .detectors import DETECTORS, IMGSZ, decode, letterbox, ort_session, to_tensor
from .metrics import evaluate, pseudo_map
from .quant import RangeProbe, head_exclusions, quantize, to_opset13
from .scenarios import CALIBRATION_CONDITIONS, TEST_CONDITIONS, degrade
from .selectors import (DEFAULT_GAMMA, DEFAULT_RHO, SelectionContext, resolve_selector, signature_features,
                        validate_selection, verify_selection)

SPLIT_CONDITIONS = {"dev": CALIBRATION_CONDITIONS, "test": TEST_CONDITIONS}
MAIN = ("CR", "MR", "US", "HF", "AC", "SBC")
ABLATION = ("SBC-U", "SA", "SBC-KC", "SBC-NF")

#: Conservative step durations (seconds, one CPU core); only consulted when a time budget is set.
STEP_SECONDS = {"cache": 60, "fp32_condition": 35, "signature_condition": 80, "probe": 110, "tune_point": 70,
                "run": {"yolov8n": 90, "yolox_tiny": 115}, "percentile": 80}


class OutOfTime(RuntimeError):
    """The next step would exceed the time budget. Finished steps are cached: run again to resume."""


def paper_plan():
    """The 44 runs of the SceneCalib-VOC v1 release as (model, selector, budget, seed, calibrator)."""
    plan = [("yolov8n", s, 64, seed, "minmax") for seed in (0, 1, 2) for s in MAIN]
    plan += [("yolox_tiny", s, 64, seed, "minmax") for seed in (0, 1) for s in MAIN]
    plan += [("yolov8n", s, 64, seed, "minmax") for seed in (0, 1) for s in ABLATION]
    plan += [("yolov8n", s, n, 0, "minmax") for n in (16, 128) for s in ("CR", "US", "SBC")]
    return plan


def environment() -> dict:
    import cv2
    import onnxruntime
    return {"python": platform.python_version(), "onnxruntime": onnxruntime.__version__,
            "numpy": np.__version__, "opencv": cv2.__version__, "machine": platform.machine()}


def save_predictions(path, preds):
    arrays = {}
    for c, lst in preds.items():
        n = np.array([len(x[1]) for x in lst])
        arrays[c + "|n"] = n
        arrays[c + "|b"] = np.concatenate([x[0] for x in lst]) if n.sum() else np.zeros((0, 4), np.float32)
        arrays[c + "|s"] = np.concatenate([x[1] for x in lst]) if n.sum() else np.zeros(0, np.float32)
        arrays[c + "|l"] = np.concatenate([x[2] for x in lst]) if n.sum() else np.zeros(0, np.int64)
    np.savez_compressed(path, **arrays)


def load_predictions(path):
    z = np.load(path)
    out = {}
    for c in sorted({k.split("|")[0] for k in z.files}):
        n = z[c + "|n"]
        o = np.concatenate([[0], np.cumsum(n)])
        b, s, l = z[c + "|b"], z[c + "|s"], z[c + "|l"]
        out[c] = [(b[o[k]:o[k + 1]], s[o[k]:o[k + 1]], l[o[k]:o[k + 1]]) for k in range(len(n))]
    return out


def load_run(run):
    return run if isinstance(run, dict) else json.loads(Path(run).read_text())


def _strip(metrics):
    return {k: v for k, v in metrics.items() if k != "ap50_cls"}


class Benchmark:
    """One detector on SceneCalib-VOC v1.

    Example::

        bench = Benchmark("yolox_tiny")                # run records go to runs/
        run = bench.run("SBC", budget=64, seed=0)     # select -> quantize -> evaluate 15 conditions
        print(run["metrics"]["fog@3"]["map50"])
    """

    def __init__(self, model="yolox_tiny", data_root=None, model_dir=None, work_dir=None, results_dir=None,
                 reference_dir=None, threads=1, time_budget=None, fresh_references=False, log=print):
        if model not in DETECTORS:
            raise KeyError(f"unknown model {model!r}; available: {', '.join(DETECTORS)}")
        self.model, self.spec = model, DETECTORS[model]
        self.voc = VOC(data_root or DEFAULT_VOC)
        self.splits = load_splits()
        self.model_dir = Path(model_dir or REPO_ROOT / "models")
        self.work = Path(work_dir or REPO_ROOT / ".cache") / model
        self.results_dir = Path(results_dir or REPO_ROOT / "runs")
        self.reference_dir = Path(reference_dir or REPO_ROOT / "benchmark")
        self.threads = threads
        self.deadline = time.time() + time_budget if time_budget else float("inf")
        self.fresh = fresh_references
        self.log = log or (lambda *a, **k: None)
        self.work.mkdir(parents=True, exist_ok=True)
        self._fp32, self._exclusions, self._anns = None, None, {}

    # ---------------------------------------------------------------------------------------- plumbing
    def need(self, seconds):
        if time.time() + seconds > self.deadline:
            raise OutOfTime(f"time budget reached before a ~{seconds:.0f}s step; run the command again to resume")

    @property
    def fp32_path(self) -> Path:
        if self._fp32 is None:
            dst = self.work / "fp32_opset13.onnx"
            if not dst.exists():
                src = self.model_dir / self.spec.filename
                if not src.exists():
                    raise FileNotFoundError(f"{src} is missing: run scripts/download_data.sh (YOLOX) "
                                            "or scripts/export_yolov8n.py (YOLOv8n)")
                to_opset13(src, dst)
            self._fp32 = dst
        return self._fp32

    @property
    def exclusions(self) -> list[str]:
        if self._exclusions is None:
            self._exclusions = head_exclusions(self.fp32_path, self.spec.decode)
        return self._exclusions

    def render(self, image_id, condition):
        """Degrade a VOC frame and letterbox it; returns (canvas, (r, px, py))."""
        return letterbox(degrade(self.voc.image(image_id), image_id, condition), self.spec)

    def feed(self, item):
        return to_tensor(self.render(*item)[0], self.spec)

    def annotations(self, split):
        if split not in self._anns:
            self._anns[split] = [self.voc.annotation(i) for i in self.splits[split]]
        return self._anns[split]

    def _reference(self, section):
        path = self.reference_dir / BENCHMARK_FILE.name
        return None if self.fresh or not path.exists() else load_reference(section, self.model, path)

    def build_cache(self, split):
        """Render every (frame, condition) of a split once into a uint8 memmap."""
        meta_path = self.work / f"canvas_{split}.meta.npy"
        if meta_path.exists():
            return
        self.need(STEP_SECONDS["cache"])
        conds, ids = SPLIT_CONDITIONS[split], self.splits[split]
        mm = np.memmap(self.work / f"canvas_{split}.u8", np.uint8, "w+", shape=(len(conds), len(ids), IMGSZ, IMGSZ, 3))
        metas = np.zeros((len(ids), 3))
        for ci, c in enumerate(conds):
            for k, i in enumerate(ids):
                mm[ci, k], metas[k] = self.render(i, c)
        mm.flush()
        del mm
        np.save(meta_path, metas)

    def _canvases(self, split):
        meta_path = self.work / f"canvas_{split}.meta.npy"
        if not meta_path.exists():
            return None
        conds, ids = SPLIT_CONDITIONS[split], self.splits[split]
        mm = np.memmap(self.work / f"canvas_{split}.u8", np.uint8, "r", shape=(len(conds), len(ids), IMGSZ, IMGSZ, 3))
        return mm, np.load(meta_path), {c: ci for ci, c in enumerate(conds)}

    def predict(self, model_path, split, conditions=None):
        """Detections of an ONNX model for every frame of ``split`` under each condition."""
        conds, ids = list(conditions or SPLIT_CONDITIONS[split]), self.splits[split]
        cache = self._canvases(split)
        sess = ort_session(model_path, self.threads)
        name = sess.get_inputs()[0].name
        out = {}
        for c in conds:
            preds = []
            for k, i in enumerate(ids):
                if cache is not None and c in cache[2]:
                    canvas, meta = cache[0][cache[2][c], k], tuple(cache[1][k])
                else:
                    canvas, meta = self.render(i, c)
                preds.append(decode(sess.run(None, {name: to_tensor(canvas, self.spec)})[0], meta, self.spec))
            out[c] = preds
        return out

    # ---------------------------------------------------------------------------------------- references
    def fp32_predictions(self, split):
        path = self.work / f"fp32_{split}.npz"
        if path.exists():
            return load_predictions(path)
        self.build_cache(split)
        res = {}
        for ci, c in enumerate(SPLIT_CONDITIONS[split]):
            part = self.work / f"fp32_{split}_c{ci}.npz"
            if not part.exists():
                self.need(STEP_SECONDS["fp32_condition"])
                save_predictions(part, self.predict(self.fp32_path, split, [c]))
            res[c] = load_predictions(part)[c]
        save_predictions(path, res)
        return res

    def fp32_metrics(self):
        """FP32 metrics per test condition (the shipped reference unless ``fresh_references``)."""
        ref = self._reference("fp32_test")
        if ref:
            return ref
        path = self.work / "fp32_test.json"
        if not path.exists():
            preds, anns = self.fp32_predictions("test"), self.annotations("test")
            path.write_text(json.dumps({c: _strip(evaluate(preds[c], anns)) for c in TEST_CONDITIONS}))
        return json.loads(path.read_text())

    def signatures(self):
        """Range signatures of the 2,400 candidates (400 pool frames x 6 calibration scenarios)."""
        shipped = self.reference_dir / f"{self.model}_signatures.npz"
        path = shipped if shipped.exists() and not self.fresh else self.work / "signatures.npz"
        if path.exists():
            z = np.load(path)
            return {k: z[k] for k in z.files}
        pool, probe = self.splits["pool"], None
        keys, mins, maxs, seconds, tensors = [], [], [], 0.0, None
        for ci, c in enumerate(CALIBRATION_CONDITIONS):
            part = self.work / f"signatures_c{ci}.npz"
            if not part.exists():
                self.need(STEP_SECONDS["signature_condition"])
                probe = probe or RangeProbe(self.fp32_path, self.work / "augmented_minmax.onnx", self.threads)
                t0 = time.time()
                mn, mx = zip(*(probe(self.feed((i, c))) for i in pool))
                np.savez(part, mn=np.stack(mn), mx=np.stack(mx), t=time.time() - t0, tensors=np.array(probe.tensors))
            z = np.load(part)
            mins.append(z["mn"])
            maxs.append(z["mx"])
            seconds += float(z["t"])
            tensors = z["tensors"]
            keys += [(i, c) for i in pool]
        sig = {"keys": np.array(keys), "mins": np.concatenate(mins), "maxs": np.concatenate(maxs),
               "tensors": tensors, "seconds": np.array(seconds)}
        np.savez(path, **sig)
        return sig

    def probe(self, budget=64, seed=100):
        """Label-free sensitivity D_s per calibration scenario (the shipped reference unless ``fresh_references``)."""
        ref = self._reference("probe")
        if ref:
            return ref
        path = self.work / "probe.json"
        if path.exists():
            return json.loads(path.read_text())
        pf = self.fp32_predictions("dev")
        self.need(STEP_SECONDS["probe"])
        rng = np.random.default_rng(seed)
        items = [(i, "clean") for i in rng.choice(self.splits["pool"], budget, replace=False)]
        t0 = time.time()
        qpath = self.work / "probe_int8.onnx"
        quantize(self.fp32_path, items, self.feed, qpath, exclude=self.exclusions)
        pq, anns = self.predict(qpath, "dev"), self.annotations("dev")
        out = {}
        for c in CALIBRATION_CONDITIONS:
            ef, eq = evaluate(pf[c], anns)["map50"], evaluate(pq[c], anns)["map50"]
            out[c] = {"disagree": 1 - pseudo_map(pq[c], pf[c]), "map_fp": ef, "map_q": eq, "drop": ef - eq}
        out["_time"] = time.time() - t0
        path.write_text(json.dumps(out, indent=1))
        return out

    def tune(self, grid=((0.25, 1.0), (0.25, 2.0), (0.5, 1.0), (0.5, 2.0)), budget=64, seed=100):
        """Select SBC's (rho, gamma) by mean development-split mAP50 (development labels only)."""
        path = self.work / "tune.json"
        if path.exists():
            return json.loads(path.read_text())
        self.build_cache("dev")
        anns, points = self.annotations("dev"), {}
        for rho, gamma in grid:
            part = self.work / f"tune_{rho}_{gamma}.json"
            if not part.exists():
                self.need(STEP_SECONDS["tune_point"])
                items, _, _ = self.select("SBC", budget, seed, rho=rho, gamma=gamma)
                qpath = self.work / "tune_int8.onnx"
                quantize(self.fp32_path, items, self.feed, qpath, exclude=self.exclusions)
                pq = self.predict(qpath, "dev")
                maps = {c: evaluate(pq[c], anns)["map50"] for c in CALIBRATION_CONDITIONS}
                part.write_text(json.dumps({"rho": rho, "gamma": gamma, "maps": maps,
                                            "mean": float(np.mean(list(maps.values()))),
                                            "worst": float(min(maps.values()))}))
            points[f"{rho}_{gamma}"] = json.loads(part.read_text())
        result = {"grid": points, "best": max(points.values(), key=lambda d: d["mean"])}
        path.write_text(json.dumps(result, indent=1))
        return result

    def prepare(self, tune=False):
        """Compute and cache everything a run needs: FP32 references, range signatures and the probe."""
        self.fp32_metrics()
        self.signatures()
        self.probe()
        if tune:
            self.tune()

    # ---------------------------------------------------------------------------------------- selection and runs
    def context(self, seed, needs_signatures=True) -> SelectionContext:
        pool = self.splits["pool"]
        if needs_signatures:
            sig = self.signatures()
            keys, features = [tuple(k) for k in sig["keys"]], signature_features(sig["mins"], sig["maxs"])
        else:
            keys, features = [(i, c) for c in CALIBRATION_CONDITIONS for i in pool], None
        prb = self.probe()
        sensitivity = {c: prb[c]["disagree"] for c in CALIBRATION_CONDITIONS}
        return SelectionContext.build(keys, pool, seed, sensitivity, features)

    def select(self, selector, budget=64, seed=0, **params):
        """Run a selector under the benchmark rules; returns (items, seconds, selector info)."""
        info = resolve_selector(selector)
        ctx = self.context(seed, info.needs_signatures)
        t0 = time.time()
        idx = validate_selection(ctx, info.fn(ctx, budget, **params), budget)
        return [ctx.keys[j] for j in idx], time.time() - t0, info

    def run_path(self, name, budget, seed, calibrator, tag=""):
        return self.results_dir / f"{self.model}_{name}{tag}_{calibrator}_N{budget}_s{seed}.json"

    def run(self, selector, budget=64, seed=0, calibrator="minmax", overwrite=False, tag="", **params):
        """Select -> quantize -> evaluate the 15 test conditions; writes a run record to ``results_dir``."""
        info = resolve_selector(selector)
        if params and not tag:
            tag = "_" + hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:6]
        path = self.run_path(info.name, budget, seed, calibrator, tag)
        if path.exists() and not overwrite:
            return json.loads(path.read_text())
        self.need(STEP_SECONDS["run"].get(self.model, 150) + (STEP_SECONDS["percentile"] if calibrator != "minmax" else 0))
        items, t_select, _ = self.select(info, budget, seed, **params)
        self.build_cache("test")
        qpath = self.work / "int8.onnx"
        t_quant = quantize(self.fp32_path, items, self.feed, qpath, method=calibrator, exclude=self.exclusions)
        t0 = time.time()
        preds = self.predict(qpath, "test")
        t_infer = time.time() - t0
        anns = self.annotations("test")
        record = {"schema": "scenecalib.run/1", "model": self.model, "method": info.name, "N": budget, "seed": seed,
                  "calib": calibrator, "kw": {"rho": DEFAULT_RHO, "gamma": DEFAULT_GAMMA, **params},
                  "items": [[str(i), str(c)] for i, c in items], "t_select": t_select, "t_quant": t_quant,
                  "t_infer": t_infer, "metrics": {c: _strip(evaluate(preds[c], anns)) for c in TEST_CONDITIONS},
                  "env": environment()}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record) + "\n")
        maps = [v["map50"] for v in record["metrics"].values()]
        self.log(f"{self.model} {info.name} N={budget} seed={seed} {calibrator}: mean mAP50 {100 * np.mean(maps):.2f}, "
                 f"worst {100 * min(maps):.2f} (select {t_select:.2f}s, quantize {t_quant:.1f}s, evaluate {t_infer:.0f}s)")
        return record

    def replay(self, run) -> str:
        """Re-derive a stored calibration set: 'identical', 'equivalent' (greedy ties) or 'different'."""
        run = load_run(run)
        info = resolve_selector(run["method"])
        ctx = self.context(run["seed"], info.needs_signatures)
        index = {(str(i), str(c)): j for j, (i, c) in enumerate(ctx.keys)}
        rows = [index[(i, c)] for i, c in run["items"]]
        return verify_selection(ctx, info, rows, run["N"], **(run.get("kw") or {}))

    def reproduce(self, run, conditions=None):
        """Re-quantize with a stored calibration set and re-evaluate; returns [(condition, stored, new)]."""
        run = load_run(run)
        qpath = self.work / "reproduce_int8.onnx"
        quantize(self.fp32_path, [tuple(x) for x in run["items"]], self.feed, qpath,
                 method=run.get("calib", "minmax"), exclude=self.exclusions)
        conds = list(conditions or TEST_CONDITIONS)
        preds, anns = self.predict(qpath, "test", conds), self.annotations("test")
        return [(c, run["metrics"][c]["map50"], evaluate(preds[c], anns)["map50"]) for c in conds]
