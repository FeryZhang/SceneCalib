# SceneCalib-VOC v1 · Benchmark protocol

This document is the normative definition of **SceneCalib-VOC v1**. Results are comparable when, and only when, they follow it. Every rule below is implemented in the `scenecalib` package and exercised by its tests.

**Contents** · [1 Task](#1-task) · [2 Data and splits](#2-data-and-splits) · [3 Scenario suite](#3-scenario-suite) · [4 Test conditions](#4-test-conditions) · [5 Candidate pool and seeds](#5-candidate-pool-and-seeds) · [6 Information available to a selector](#6-information-available-to-a-selector) · [7 Conversion toolchain](#7-conversion-toolchain) · [8 Detectors and post-processing](#8-detectors-and-post-processing) · [9 Metrics and aggregation](#9-metrics-and-aggregation) · [10 Reference statistics](#10-reference-statistics) · [11 Run records](#11-run-records) · [12 Provenance](#12-provenance)

---

## 1. Task

Given a floating-point detector *f*, a pool of unlabeled candidate frames rendered under six calibration scenarios, and a budget *N*, a **selector** returns a calibration set **B** of *N* frames drawn from *N* distinct source frames. The benchmark converts *f* to INT8 with **B** through a fixed toolchain and evaluates the INT8 model on a disjoint test split under 15 conditions. Only the selector varies between entries; data, conversion and evaluation are fixed.

## 2. Data and splits

| Item | Specification |
|:--|:--|
| Source | PASCAL VOC2007 *test* set · 4,952 images · 20 classes |
| Split rule | sorted image ids permuted with `numpy.random.default_rng(2024)`; first 400 → **pool**, next 200 → **dev**, next 200 → **test** |
| Frozen file | the `splits` section of [`benchmark/scenecalib_voc_v1.json`](../benchmark/scenecalib_voc_v1.json); `scenecalib splits` checks a local VOC copy against it |
| Disjointness | every rendering of a source frame stays in the split of that frame, so no scene content is shared between calibration, development and test |
| Annotations | VOC boxes in the VOC pixel convention; objects flagged *difficult* are ignored by every metric |

## 3. Scenario suite

A rendering is a pure function of the source image, its VOC id and the condition string:

* random stream `numpy.random.default_rng(zlib.crc32(f"{image_id}|{condition}"))`, one stream per (frame, condition);
* processing in float32 on [0, 1], clipping after every component, conversion back to uint8 with round-half-up;
* compound conditions (`a@s+b@t`) apply their components left to right with the shared stream.

| Kind | Code | Physical model | Sev. 1 | Sev. 2 | Sev. 3 | Sev. 4 | Sev. 5 |
|:--|:-:|:--|--:|--:|--:|--:|--:|
| `lowlight` | LL | exposure *e* in linear intensity (γ = 2.2) with Poisson–Gaussian noise σ² = *a*·*I* + σ<sub>r</sub>² | *e* 0.45 | 0.28 | 0.15 | 0.08 | 0.045 |
| `fog` | FG | atmospheric scattering *I*·*t* + *A*(1 − *t*), *t* = exp(−β*d*), smooth random 6×6 transmission field + vertical depth prior, *A* ∈ [0.85, 0.90] | β 0.30 | 0.55 | 0.85 | 1.25 | 1.80 |
| `motion` | MB | linear kernel of length *L*, orientation uniform in [0°, 180°) | *L* 5 px | 9 | 13 | 19 | 27 |
| `noise` | GN | additive white Gaussian noise | σ 0.03 | 0.05 | 0.08 | 0.11 | 0.15 |
| `contrast` | LC | (*I* − μ)·*c* + μ around the frame mean μ | *c* 0.60 | 0.45 | 0.32 | 0.22 | 0.14 |
| `jpeg` | JP | JPEG re-encoding | *q* 35 | 22 | 14 | 9 | 6 |
| `defocus` | DF | disk point-spread function of radius *r* | *r* 2 px | 3 | 4 | 6 | 8 |
| `impulse` | IP | salt-and-pepper corruption of a fraction *p* | *p* 1 % | 2.5 % | 4.5 % | 7 % | 10 % |
| `overexp` | OE | *I*·*g* + *o*, then clipping | 1.3, 0.05 | 1.5, 0.10 | 1.8, 0.15 | 2.1, 0.20 | 2.5, 0.25 |

Low-light noise parameters (*a*, σ<sub>r</sub>) per severity: (5·10⁻⁴, 5·10⁻⁴), (10⁻³, 10⁻³), (2·10⁻³, 1.5·10⁻³), (3·10⁻³, 2·10⁻³), (4·10⁻³, 2.5·10⁻³). The implementation is [`scenecalib/scenarios.py`](../scenecalib/scenarios.py).

## 4. Test conditions

| Group | Conditions | Enters calibration, probing or tuning? |
|:--|:--|:-:|
| Clean | `clean` (CL) | yes |
| Seen | `lowlight@3` (LL3) · `fog@3` (FG3) · `motion@3` (MB3) · `noise@3` (GN3) · `contrast@3` (LC3) | yes |
| Held-out severity | `lowlight@5` (LL5) · `motion@5` (MB5) · `noise@5` (GN5) | **no** |
| Held-out type | `jpeg@3` (JP3) · `defocus@3` (DF3) · `impulse@3` (IP3) · `overexp@3` (OE3) | **no** |
| Compound | `motion@2+lowlight@3` (MB2+LL3) · `fog@3+noise@2` (FG3+GN2) | **no** |

The six **calibration scenarios** are `clean` and the five seen degradations at severity 3.

## 5. Candidate pool and seeds

* **Candidates.** 400 pool frames × 6 calibration scenarios = 2,400 `(image_id, scenario)` rows, ordered scenario-major, then in pool order.
* **Per-seed candidate subset.** For seed *s*, `rng = numpy.random.default_rng(1000 + s)`. Its first draw, `rng.choice(pool, 300, replace=False)`, selects 75 % of the pool source frames; only their renderings may be chosen. The same generator is then passed to the selector, which must use it for all randomness.
* **Budgets.** *N* = 64 is the main budget; the budget sweep uses *N* ∈ {16, 64, 128}.
* **Seeds.** *N* = 64: seeds {0, 1, 2} for YOLOv8n and {0, 1} for YOLOX-Tiny. Budget sweep: seed 0, the seed shared by every budget.
* **Matched seeds.** Two methods are compared only on the seeds they share. Every table produced by `scenecalib report` applies this rule.

## 6. Information available to a selector

| Allowed | Not allowed |
|:--|:--|
| candidate images and their renderings (unlabeled) | any test-split image, label or prediction |
| the FP32 model, its activations and range signatures | labels of candidate-pool frames |
| FP32 and INT8 outputs on the development split | changes to the toolchain of section 7 |
| development-split labels, for hyperparameter selection only | |

A selection is valid when it has exactly *N* rows, *N* distinct source frames and only rows of the seed's candidate subset (`scenecalib.selectors.validate_selection`).

## 7. Conversion toolchain

| Step | Specification |
|:--|:--|
| Graph | ONNX, upgraded to opset 13 with `onnx.version_converter` when older |
| Converter | `onnxruntime.quantization.quantize_static`, `QuantFormat.QDQ` |
| Weights | INT8, symmetric, per channel |
| Activations | UINT8, asymmetric, per tensor |
| Range estimator | `CalibrationMethod.MinMax` (Percentile 99.99 with strided collection is available as a secondary calibrator) |
| Kept in FP32 | the box-decoding tail after the last prediction convolutions: YOLOX — every node between the last `Conv` layers and the output; YOLOv8 — `/model.22/` nodes outside the `cv2` / `cv3` branches |
| Runtime | `CPUExecutionProvider`, one intra-op thread |

## 8. Detectors and post-processing

| Detector | Source | Input | Params |
|:--|:--|:--|--:|
| YOLOX-Tiny | official ONNX of YOLOX release 0.1.1rc0 (Apache-2.0) | 416 × 416, top-left letterbox (pad 114), BGR 0–255 | 5.06 M |
| YOLOv8n | Ultralytics YOLOv8n, `scripts/export_yolov8n.py` (AGPL-3.0) | 416 × 416, centred letterbox (pad 114), RGB 0–1 | 3.2 M |

Both detectors are COCO-trained and evaluated on the 20 VOC classes through a one-to-one class mapping; the other COCO classes are dropped. Post-processing: confidence threshold 0.001, top-1000 candidates before NMS, class-aware NMS at IoU 0.65 (YOLOX) or 0.70 (YOLOv8), at most 100 detections per frame.

## 9. Metrics and aggregation

| Metric | Definition |
|:--|:--|
| mAP<sub>50</sub> | VOC all-point interpolated AP at IoU 0.5, averaged over the 20 classes; *difficult* objects ignored |
| mAP<sub>50:95</sub> | the same, averaged over IoU 0.50 : 0.05 : 0.95 |
| **Mean (15)** — primary | mean of mAP<sub>50</sub> over the 15 test conditions |
| **Worst** — secondary | lowest mAP<sub>50</sub> among the 15 conditions |
| Group means | clean, seen, held-out severity, held-out type, compound |
| Gap Δ | INT8 − FP32 mAP<sub>50</sub> per condition; Δ mean and Δ worst (most negative) |
| Recall at score ≥ 0.3 | fraction of non-difficult objects matched at IoU ≥ 0.5 by a detection with score ≥ 0.3, for persons, small objects (box area below 1 % of the image) and truncated objects; averaged over the 14 degraded conditions |

Aggregation over seeds reports the mean and the population standard deviation (ddof = 0).

## 10. Reference statistics

Frozen with v1 in [`benchmark/`](../benchmark) and used by default, so that every selection is defined by the release (`--fresh-references` recomputes them):

| Location | Content |
|:--|:--|
| `scenecalib_voc_v1.json` → `fp32_test.{model}` | FP32 metrics per test condition, the reference of every Δ |
| `scenecalib_voc_v1.json` → `probe.{model}` | probe disagreement D<sub>s</sub> per calibration scenario (probe model: 64 random clean pool frames drawn with `default_rng(100)`), with development mAP<sub>50</sub> |
| `scenecalib_voc_v1.json` → `tune.yolov8n` | SBC hyperparameter search on the YOLOv8n development split; selected ρ = 0.5, γ = 2, reused unchanged for YOLOX-Tiny and every budget |
| `yolox_tiny_signatures.npz` | range signatures of the 2,400 YOLOX-Tiny candidates (min and max of 280 calibrated tensors) |

## 11. Run records

Every run writes one JSON record to `runs/{model}_{method}_{calibrator}_N{N}_s{seed}.json`; the 44 records of the release are collected in [`results/runs.jsonl`](../results/runs.jsonl), one record per line:

| Field | Content |
|:--|:--|
| `model`, `method`, `N`, `seed`, `calib`, `kw` | configuration (`kw`: selector parameters) |
| `items` | the calibration set, in selection order, as `[voc_image_id, scenario]` pairs |
| `metrics[condition]` | `map50`, `map5095`, `rec_all`, `rec_person`, `rec_small`, `rec_trunc` and the object counts |
| `t_select`, `t_quant`, `t_infer` | wall time in seconds of selection, conversion and the 15 × 200-frame evaluation |
| `schema`, `env` | record version and software versions (records written by v1.0 of the package) |

## 12. Provenance

| Artifact | SHA-256 |
|:--|:--|
| `VOCtest_06-Nov-2007.zip` (mirror used by `scripts/download_data.sh`) | `a5b13ab807f50802ac4651daac9d526d0236116be4b3e09626bfc35ca1338d9a` |
| `yolox_tiny.onnx` (YOLOX release 0.1.1rc0) | `427cc366d34e27ff7a03e2899b5e3671425c262ea2291f88bb942bc1cc70b0f7` |

The released runs were produced with Python 3.12, ONNX Runtime 1.31, NumPy 2.5 and OpenCV 5.0 on one core of an Intel Xeon at 2.1 GHz with AVX-512 VNNI.
