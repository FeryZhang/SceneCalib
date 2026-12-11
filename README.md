<div align="center">

<img alt="SceneCalib: which N frames should calibrate your INT8 detector?" src="assets/banner.png" width="100%">

<h3>A scenario-stratified benchmark for calibration-set selection<br>in INT8 post-training quantization of edge perception models</h3>

**Fengyuan Zhang**<sup>1 ✉</sup> &nbsp;·&nbsp; **Wenbin Shang**<sup>2</sup><br>
<sup>1</sup>New York University &nbsp;·&nbsp; <sup>2</sup>University of Glasgow &nbsp;·&nbsp; <sup>✉</sup>&nbsp;fz2240@nyu.edu

<p>
<a href="paper/SBC_paper.pdf"><img alt="Paper: PDF" src="https://img.shields.io/badge/paper-PDF-b31b1b?style=flat-square"></a>
<a href="docs/PROTOCOL.md"><img alt="Benchmark: SceneCalib-VOC v1" src="https://img.shields.io/badge/benchmark-SceneCalib--VOC%20v1-6f42c1?style=flat-square"></a>
<a href="docs/RESULTS.md"><img alt="Released runs: 44" src="https://img.shields.io/badge/released%20runs-44-2ea043?style=flat-square"></a>
<img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white">
<img alt="ONNX Runtime: INT8 QDQ" src="https://img.shields.io/badge/ONNX%20Runtime-INT8%20QDQ-005ced?style=flat-square">
<a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-lightgrey?style=flat-square"></a>
</p>

<b>
<a href="#overview">Overview</a> ·
<a href="#leaderboard">Leaderboard</a> ·
<a href="#key-findings">Findings</a> ·
<a href="#reference-method-scenario-balanced-calibration">Method</a> ·
<a href="#quick-start">Quick start</a> ·
<a href="docs/ADD_YOUR_METHOD.md">Add a method</a> ·
<a href="docs/PROTOCOL.md">Protocol</a> ·
<a href="docs/RESULTS.md">Full results</a> ·
<a href="#citation">Citation</a>
</b>

</div>

<br>

## Overview

Static **post-training quantization (PTQ)** turns a floating-point detector into an INT8 model with the help of a small *calibration set*: a few dozen frames that fix the numerical range of every activation tensor. On vehicles, drones, robots and roadside units, that set is usually drawn at random from ordinary daytime footage, while the deployed camera later faces night, fog, motion blur, sensor noise and low contrast. The calibration set is the only data the conversion ever sees, yet its composition is rarely measured.

**SceneCalib** turns *"which N frames should calibrate the model?"* into a controlled, reproducible benchmark, and ships a reference answer: **Scenario-Balanced Calibration (SBC)**.

> [!IMPORTANT]
> **The default practice hides where INT8 loses accuracy.** Calibrating on ordinary frames leaves clean accuracy intact (Δ = +0.4 and +0.0 mAP<sub>50</sub> points for YOLOv8n and YOLOX-Tiny), while degraded conditions lose up to **3.8** and **4.3** points. An acceptance test on clean data certifies a conversion that night and fog cameras experience very differently.

<table>
<tr>
<td width="33%" valign="top">

**🧪 A controlled benchmark**

Fifteen test conditions in five groups (clean, seen degradations, held-out severities, held-out degradation types, compound degradations), rendered deterministically from PASCAL VOC2007 on source-frame-disjoint splits.

</td>
<td width="33%" valign="top">

**🧩 One plug-in interface**

Ten selectors behind one function signature, from the default practice to SBC. A new method is a single decorated Python function; budget, distinct sources and test-data isolation are enforced by the runner.

</td>
<td width="33%" valign="top">

**🔁 Reproducible by construction**

44 released runs, each with its exact calibration set. Continuous integration re-derives 30 of them from the frozen protocol and checks them frame by frame; `scenecalib replay` covers the rest locally.

</td>
</tr>
</table>

### At a glance

| | |
|:--|:--|
| **Source data** | PASCAL VOC2007 test · 4,952 images · 20 classes |
| **Splits** | 400 candidate-pool · 200 development · 200 test source frames, frozen and source-disjoint |
| **Calibration scenarios** | clean + low light, fog, motion blur, Gaussian noise, low contrast at severity 3 → 2,400 candidates |
| **Test conditions** | 15 in 5 groups: 1 clean · 5 seen · 3 held-out severities · 4 held-out types · 2 compound |
| **Detectors** | YOLOX-Tiny (5.06 M parameters) · YOLOv8n (3.2 M parameters), COCO-trained, evaluated on the 20 VOC classes |
| **Conversion** | ONNX Runtime static quantization · QDQ · INT8 per-channel weights · UINT8 activations · MinMax · decoding tail in FP32 |
| **Budgets** | N = 64 (main) · N = 16 and 128 (sweep) |
| **Metrics** | mAP<sub>50</sub> per condition · mean and worst over the 15 conditions · INT8 − FP32 gap · recall at score 0.3 for persons, small and truncated objects · mAP<sub>50:95</sub> |
| **Seeds** | 3 (YOLOv8n) and 2 (YOLOX-Tiny) at N = 64; every comparison on matched seeds |
| **Compute** | one CPU core: selection < 0.1 s, conversion 7–11 s, a 15-condition evaluation 1.1–1.5 min |

### How a run works

```mermaid
flowchart LR
    subgraph POOL["Candidate pool · 400 frames × 6 scenarios"]
        direction TB
        C1["clean"]
        C2["low light · fog · motion blur<br/>noise · low contrast"]
    end
    DEV["Development split<br/>200 frames"]
    SEL{{"Selector<br/>N frames · distinct sources"}}
    ORT["ONNX Runtime static INT8<br/>QDQ · U8S8 · MinMax"]
    TEST["Test split<br/>200 frames × 15 conditions"]
    REC["Run record<br/>calibration set · metrics · timing"]
    POOL --> SEL
    DEV -.->|"sensitivity probe"| SEL
    SEL --> ORT --> TEST --> REC
```

## Scenario suite

<img alt="The 15 test conditions rendered on a synthetic test chart" src="assets/scenario_gallery.jpg" width="100%">

<sub>The 15 test conditions rendered on a synthetic test chart; benchmark frames come from PASCAL VOC2007. Every rendering is a pure function of the frame id and the condition string, seeded with CRC32, so any benchmark frame can be regenerated bit-exactly.</sub>

| Code | Degradation | Physical model | Severity 3 | Severity 5 | Role |
|:-:|:--|:--|:-:|:-:|:--|
| LL | Low light | exposure scaling in linear intensity with Poisson–Gaussian sensor noise | exposure 0.15 | 0.045 | seen · held-out severity |
| FG | Fog | atmospheric scattering, smooth random transmission field, depth prior | β = 0.85 | 1.80 | seen |
| MB | Motion blur | linear kernel with random orientation | 13 px | 27 px | seen · held-out severity |
| GN | Gaussian noise | additive white noise | σ = 0.08 | 0.15 | seen · held-out severity |
| LC | Low contrast | intensity scaling around the frame mean | × 0.32 | × 0.14 | seen |
| JP | JPEG | lossy re-encoding | q = 14 | q = 6 | held-out type |
| DF | Defocus blur | disk point-spread function | r = 4 px | 8 px | held-out type |
| IP | Impulse noise | salt-and-pepper corruption | 4.5 % | 10 % | held-out type |
| OE | Over-exposure | gain and offset with clipping | × 1.8 + 0.15 | × 2.5 + 0.25 | held-out type |
| ⊕ | Compound | MB2 → LL3 and FG3 → GN2, applied in order | — | — | compound |

The full parameter table for all five severities is in the [protocol](docs/PROTOCOL.md#3-scenario-suite).

## Leaderboard

<!-- scenecalib:leaderboard:start -->
**YOLOv8n** · N = 64 · MinMax · seeds 0, 1, 2

| # | Method | Clean | Seen | H-sev. | H-type | Comp. | Mean (15) | Worst | Δ mean | Δ worst |
| :-: | :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
|  | *FP32 reference* | *75.99* | *64.92* | *35.69* | *62.32* | *48.21* | *56.89* | *18.03* |  |  |
| 1 | **SBC** · Scenario-Balanced ★ | 76.17 | **64.12** | **34.12** | 61.47 | 46.58 | **55.88<sub>±0.37</sub>** | 15.17<sub>±0.52</sub> | **−1.02** | −3.23 |
| 2 | US · Uniform-Scenario | 74.79 | 63.87 | 33.86 | 61.52 | **46.76** | 55.69<sub>±0.06</sub> | **15.65<sub>±0.25</sub>** | −1.20 | **−3.22** |
| 3 | HF · Hard-First | 76.01 | 63.88 | 33.97 | 61.46 | 45.09 | 55.55<sub>±0.19</sub> | 14.52<sub>±0.74</sub> | −1.34 | −3.83 |
| 4 | AC · Activation-Coverage | 75.81 | 63.82 | 33.63 | 61.14 | 45.53 | 55.43<sub>±0.12</sub> | 14.40<sub>±0.85</sub> | −1.46 | −4.34 |
| 5 | MR · Mixed-Random | 75.17 | 63.67 | 33.80 | **61.88** | 44.46 | 55.43<sub>±0.35</sub> | 15.06<sub>±0.54</sub> | −1.47 | −4.75 |
| 6 | CR · Clean-Random | **76.39** | 63.64 | 33.61 | 61.00 | 45.60 | 55.38<sub>±0.43</sub> | 15.22<sub>±0.79</sub> | −1.52 | −4.13 |

**YOLOX-Tiny** · N = 64 · MinMax · seeds 0, 1

| # | Method | Clean | Seen | H-sev. | H-type | Comp. | Mean (15) | Worst | Δ mean | Δ worst |
| :-: | :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
|  | *FP32 reference* | *79.93* | *68.06* | *36.05* | *64.60* | *50.51* | *59.19* | *16.07* |  |  |
| 1 | AC · Activation-Coverage | 80.07 | 67.29 | 35.04 | **63.90** | 47.50 | **58.15<sub>±0.30</sub>** | 15.06<sub>±0.08</sub> | **−1.04** | −4.18 |
| 2 | HF · Hard-First | **80.78** | 67.29 | **35.08** | 63.43 | **48.00** | 58.14<sub>±0.17</sub> | 15.52<sub>±0.55</sub> | −1.04 | **−3.15** |
| 3 | **SBC** · Scenario-Balanced ★ | 79.90 | **67.61** | 34.95 | 63.19 | 47.14 | 57.99<sub>±0.36</sub> | **16.40<sub>±0.83</sub>** | −1.20 | −3.94 |
| 4 | MR · Mixed-Random | 80.30 | 66.71 | 34.72 | 63.46 | 46.37 | 57.64<sub>±0.47</sub> | 15.02<sub>±0.23</sub> | −1.55 | −5.24 |
| 5 | US · Uniform-Scenario | 80.41 | 66.46 | 34.37 | 63.49 | 47.19 | 57.61<sub>±0.11</sub> | 15.42<sub>±0.38</sub> | −1.58 | −4.35 |
| 6 | CR · Clean-Random | 79.94 | 66.55 | 34.48 | 63.10 | 46.82 | 57.48<sub>±0.23</sub> | 14.74<sub>±0.02</sub> | −1.71 | −4.53 |

<sub>mAP50 (%) on the 200-frame test split. Clean · Seen (severity 3) · Held-out severity · Held-out type · Compound are group means; Mean and Worst run over all 15 conditions (mean ± std over seeds); Δ = INT8 − FP32 in points. Bold: best INT8 entry per column. ★ reference method. Generated by <code>scenecalib report</code>.</sub>
<!-- scenecalib:leaderboard:end -->

<img alt="Mean versus worst-condition accuracy of every method" src="assets/leaderboard.png" width="100%">

> [!NOTE]
> The complete tables (per-condition gaps, recalls, mAP<sub>50:95</sub>, ablation, budget sweep, calibration-set composition, probe values and the run inventory) are in **[docs/RESULTS.md](docs/RESULTS.md)**, regenerated from the run records by `scenecalib report`.

## Key findings

### 1 · Clean-only calibration hides the INT8 loss

With the default practice (CR), the INT8 YOLOv8n loses accuracy in all 14 degraded conditions while matching FP32 on clean frames. The largest losses fall on conditions the calibration never saw: compound fog-plus-noise (−3.8), defocus (−3.1) and severe motion blur (−2.8) for YOLOv8n; compound fog-plus-noise (−4.3), fog (−3.7) and defocus (−3.3) for YOLOX-Tiny.

<img alt="INT8 minus FP32 mAP50 per test condition and method" src="assets/gap_heatmap.png" width="100%">

### 2 · Scenario-aware calibration improves on the default for both detectors

Every scenario-aware strategy raises the 15-condition mean above clean-only calibration on both detectors. **SBC** gives the best mean on YOLOv8n (55.88 % versus 55.38 %; the mean INT8 gap shrinks from 1.52 to 1.02 points, −33 %) and the best worst-condition accuracy on YOLOX-Tiny (14.74 % → 16.40 %), and it is the only strategy that ranks first on the primary or the secondary metric for both detectors. The single-idea baselines split by detector: hard-first allocation and pure activation coverage lead the YOLOX-Tiny mean, yet give the lowest worst-condition accuracy on YOLOv8n.

### 3 · Under MinMax, more random frames can make the model worse

MinMax ranges are the union of per-frame extremes, so every additional random clean frame can only widen them. On YOLOv8n (seed 0 at every budget), 16 random clean frames lose 0.64 points on average, while 64 and 128 frames lose 1.94 and 1.73 points, and the loss on the worst-hit condition grows from 2.68 to 5.23 and 5.60 points. Scenario-aware selection reverses the trend: the mean loss of SBC falls from 1.57 to 1.41 and 1.16 points, and the worst-condition accuracy of uniform allocation rises from 14.3 % to 15.7 % and 16.6 %.

<img alt="INT8 accuracy loss versus calibration budget" src="assets/budget.png" width="100%">

### 4 · Representative beats random under the same quotas; unconstrained diversity collapses

Under identical SBC quotas (matched seeds 0 and 1), facility-location selection improves the mean by **+0.58** points over random frames (55.63 % versus 55.05 %). A diversity-seeking k-center selector reaches the same mean (55.66 %) but widens 39 % of the calibrated ranges relative to clean random calibration. Activation coverage without scenario structure concentrates 30–37 of its 64 frames in fog on both detectors and yields the lowest worst-condition accuracy on YOLOv8n (14.40 %).

<img alt="Scenario composition of the 64-frame calibration sets" src="assets/composition.png" width="100%">

### 5 · The clean floor is the knob for harsher shifts

The floor ρ = 0.5 selected on the development split is conservative for the held-out test conditions. Removing it (SBC-NF) gives the strongest configuration of the ablation: 56.05 % mean accuracy, 15.79 % on the worst condition and a mean INT8 gap of only 0.85 points, with clean accuracy still above the default (76.55 % versus 76.37 %, matched seeds).

## Reference method: Scenario-Balanced Calibration

With MinMax calibration, the range of every activation tensor *l* is the union of the per-frame extremes of the calibration set:

```math
a_l(\mathcal{B}) = \min_{x\in\mathcal{B}} m_l(x), \qquad b_l(\mathcal{B}) = \max_{x\in\mathcal{B}} M_l(x), \qquad \Delta_l = \frac{b_l - a_l}{255}
```

The INT8 model therefore depends on the calibration set only through the frames that set these extremes, and adding a frame can only widen a range. SBC turns this observation into a label-free, four-step procedure:

| | Step | Computation | Cost on one core |
|:-:|:--|:--|:--|
| ① | **Range signatures** | minimum and maximum of every calibrated tensor for each candidate, from ONNX Runtime's own calibration graph | 193 s (YOLOv8n) · 298 s (YOLOX-Tiny), once |
| ② | **Sensitivity probe** | D<sub>s</sub>: disagreement between INT8 and FP32 detections per scenario on the unlabeled development split | 37 s · 45 s, once |
| ③ | **Allocation** | a floor of ⌈ρN⌉ clean frames; the remaining quotas proportional to D<sub>s</sub><sup>γ</sup> | < 1 ms |
| ④ | **Representative selection** | greedy facility location in signature space within each scenario, a (1 − 1/e)-approximation | 0.06 s |

```math
\phi(x)=\big[\psi\big(M_l(x)\big),\ \psi\big(-m_l(x)\big)\big]_{l=1}^{L},\qquad \psi(u)=\log\big(1+\max(u,0)\big)
```

```math
D_s = 1-\mathrm{mAP}_{50}\big(Q(f;\mathcal{B}_{\mathrm{probe}}),\ f;\ \mathcal{V}_s\big),\qquad n_0=\lceil\rho N\rceil,\qquad n_s\propto (N-n_0)\,D_s^{\gamma}
```

```math
F_s(S)=\sum_{j\in\mathcal{C}_s}\ \max_{i\in S}\ \exp\!\Big(-\lVert\phi(x_j)-\phi(x_i)\rVert^{2}/h^{2}\Big)
```

| Probe sensitivity D<sub>s</sub> (%) | CL | LL3 | FG3 | MB3 | GN3 | LC3 | SBC quotas at N = 64 |
|:--|--:|--:|--:|--:|--:|--:|:--|
| YOLOv8n | 1.65 | 4.31 | 6.07 | **10.09** | 1.83 | **10.03** | 32 CL · 13 MB · 12 LC · 5 FG · 2 LL · 0 GN |
| YOLOX-Tiny | 1.54 | 4.44 | 3.34 | **12.06** | 2.68 | 6.69 | 32 CL · 20 MB · 6 LC · 3 LL · 2 FG · 1 GN |

ρ = 0.5 and γ = 2 were selected on the YOLOv8n development split and reused unchanged for YOLOX-Tiny and every budget.

<p align="center">
<img alt="Range shift of degraded inputs and probe sensitivity" src="assets/mechanism.png" width="62%">
<br><sub>From the paper: (a) degraded inputs shrink per-tensor maxima relative to the clean rendering of the same frame; (b) the label-free probe.</sub>
</p>

## Quick start

```bash
# from the root of a clone of this repository
python -m pip install -e ".[dev]"

bash scripts/download_data.sh        # VOC2007 test (≈ 440 MB) + YOLOX-Tiny ONNX, SHA-256 verified
pytest -q                            # unit tests + replay of the released calibration sets

# select → quantize → evaluate on 15 conditions; run records are written to runs/
scenecalib run --model yolox_tiny --selector SBC --budget 64 --seeds 0 1
scenecalib run --model yolox_tiny --selector CR  --budget 64 --seeds 0 1
scenecalib report --results runs --out runs/RESULTS.md
```

YOLOv8n is exported with `pip install ultralytics && python scripts/export_yolov8n.py`; Ultralytics (AGPL-3.0) is not a dependency of SceneCalib.

### Python API

```python
from scenecalib import Benchmark
from scenecalib.data import load_runs

bench = Benchmark("yolox_tiny")

items, seconds, _ = bench.select("SBC", budget=64, seed=0)   # [(voc_image_id, scenario), ...]
run = bench.run("SBC", budget=64, seed=0)                     # quantize, then evaluate 15 conditions
print(run["metrics"]["fog@3+noise@2"]["map50"])

released = {r["id"]: r for r in load_runs()}                  # the 44 released run records
bench.reproduce(released["yolox_tiny_SBC_minmax_N64_s0"], conditions=["clean", "fog@3"])
```

### Add your own selector

```python
# my_selectors.py
import numpy as np
from scenecalib import register
from scenecalib.selectors import random_within


@register("NoNoise", description="uniform quotas without Gaussian-noise frames", needs_signatures=False)
def no_noise(ctx, budget, **_):
    keep = [s for s, c in enumerate(ctx.scenarios) if c != "noise@3"]
    quotas = np.zeros(len(ctx.scenarios), int)
    quotas[keep] = budget // len(keep)
    quotas[keep[: budget - quotas.sum()]] += 1
    return random_within(ctx, quotas)
```

```bash
scenecalib run --model yolox_tiny --selector my_selectors.py:no_noise --budget 64 --seeds 0 1
```

The selection context, the helper functions and the submission checklist are documented in **[docs/ADD_YOUR_METHOD.md](docs/ADD_YOUR_METHOD.md)**.

<details>
<summary><b>Command reference</b></summary>

| Command | Purpose |
|:--|:--|
| `scenecalib list` | selectors and test conditions |
| `scenecalib splits [--write]` | check a local VOC copy against the frozen splits |
| `scenecalib prepare --models …` | FP32 references, range signatures and the probe, cached in `.cache/` |
| `scenecalib run --model … --selector … --budget … --seeds …` | select, quantize and evaluate; one JSON record per run in `runs/` |
| `scenecalib suite` | the 44 runs of the release, resumable |
| `scenecalib replay [SOURCE…] [--id …]` | re-derive released (default) or stored calibration sets and check them frame by frame |
| `scenecalib reproduce [SOURCE…] --id … [--conditions …]` | re-quantize from stored calibration sets and compare accuracies |
| `scenecalib report [--results SOURCE…] [--readme README.md] [--figures assets]` | RESULTS.md, leaderboard CSV, README block and figures |

A SOURCE is a JSON-lines file such as `results/runs.jsonl`, a JSON run record or a directory of them. Common options: `--data-root`, `--model-dir`, `--work-dir`, `--results`, `--threads` and `--time-budget SECONDS`, which stops cleanly before a step that would exceed the budget; the same command then resumes from the cache (exit code 3 means "run me again").

</details>

## Reproducing the release

```bash
scenecalib prepare --models yolov8n yolox_tiny       # FP32 references, range signatures, probe
scenecalib suite                                     # the 44 runs of SceneCalib-VOC v1, written to runs/
scenecalib replay                                    # released calibration sets, re-derived and checked
scenecalib reproduce --id yolox_tiny_SBC_minmax_N64_s0 --conditions clean fog@3
python scripts/make_assets.py                        # leaderboard, docs/RESULTS.md and figures
```

| Step (one CPU core) | YOLOv8n | YOLOX-Tiny |
|:--|--:|--:|
| Range signatures, 2,400 candidates | 3.2 min | 5.0 min |
| Sensitivity probe | 37 s | 45 s |
| One run: selection, conversion, 15 × 200 evaluations | ≈ 1.3 min | ≈ 1.7 min |
| Full release (44 runs: 32 YOLOv8n, 12 YOLOX-Tiny) | ≈ 50 min | ≈ 25 min |

| Reproducibility check | Result |
|:--|:--|
| Frozen splits | regenerated from VOC2007; every frame of the 44 released calibration sets lies in the frozen pool |
| Calibration sets | re-derived from the protocol and checked frame by frame in CI. All 26 random-family sets are identical. With the shipped YOLOX-Tiny signatures, both activation-coverage sets are identical and both SBC sets are equivalent: every pick maximizes the greedy gain, and the only differences are exact floating-point ties (seed 0 selects the same 64 frames in a different order; seed 1 swaps one tied frame). The 14 signature-based YOLOv8n sets replay with `scenecalib replay` after `scenecalib prepare` |
| FP32 references | identical when recomputed (YOLOX-Tiny: clean 79.93, FG3 73.91, MB5 16.08) |
| INT8 accuracies | depend on the ONNX Runtime build: re-quantizing released calibration sets with version 1.29 instead of 1.31 moved per-condition mAP<sub>50</sub> by −0.21 to +0.72 points on the conditions checked, so methods are compared within one environment |

## Released artifacts

```text
results/
├── runs.jsonl                  the 44 run records, one per line: configuration, calibration set,
│                               15-condition metrics and timing
└── leaderboard.csv             main, ablation and budget tables (mean and std over matched seeds)
benchmark/
├── scenecalib_voc_v1.json      frozen splits + reference statistics (FP32 metrics, probe sensitivities,
│                               tuning grid)
└── yolox_tiny_signatures.npz   range signatures of the 2,400 YOLOX-Tiny candidates
```

<details>
<summary><b>Run-record schema</b></summary>

One line of `results/runs.jsonl`, shortened:

```json
{
  "model": "yolox_tiny", "method": "SBC", "N": 64, "seed": 0, "calib": "minmax",
  "kw": {"rho": 0.5, "gamma": 2.0},
  "items": [["000123", "clean"], ["004567", "motion@3"], "..."],
  "t_select": 0.06, "t_quant": 10.6, "t_infer": 87.0,
  "metrics": {
    "clean":   {"map50": 0.7933, "map5095": 0.53, "rec_person": 0.81, "rec_small": 0.42, "rec_trunc": 0.62, "...": "..."},
    "fog@3":   {"...": "..."}
  }
}
```

The normative description is in [PROTOCOL.md, section 11](docs/PROTOCOL.md#11-run-records).

</details>

## Repository layout

```text
SceneCalib/
├── scenecalib/            Python package
│   ├── scenarios.py       9 degradation models × 5 severities, deterministic rendering, condition groups
│   ├── data.py            VOC2007 reader, frozen benchmark definition, run records
│   ├── detectors.py       YOLOX and YOLOv8 specifications, letterbox, decoding
│   ├── quant.py           ONNX Runtime static INT8, decoding-tail exclusion, range signatures
│   ├── selectors.py       selector registry, protocol validation and replay checks, ten built-in selectors
│   ├── metrics.py         VOC mAP, operating-point recalls, label-free FP32/INT8 agreement
│   ├── bench.py           resumable runner: caches, references, runs, replay, reproduction
│   ├── report.py          leaderboard, RESULTS.md, CSV export, figures
│   └── cli.py             the `scenecalib` command
├── benchmark/             frozen benchmark definition and YOLOX-Tiny range signatures
├── results/               released run records and the leaderboard table
├── docs/                  PROTOCOL.md · ADD_YOUR_METHOD.md · RESULTS.md
├── scripts/               data download, YOLOv8n export, figure rendering
├── tests/                 unit tests and calibration-set replay (run in CI)
├── assets/                README figures
└── paper/                 SBC_paper.pdf
```

## FAQ

<details>
<summary><b>Why synthetic degradations rather than real night or fog recordings?</b></summary>

Synthetic rendering gives controlled severities and paired renderings of the same source frame, so an accuracy change is attributable to the condition rather than to scene content. Held-out degradation types, held-out severities and compound conditions then test whether a calibration strategy generalizes beyond what it saw. Real adverse-condition sources are on the roadmap.
</details>

<details>
<summary><b>Why PASCAL VOC2007 test?</b></summary>

It is compact (≈ 440 MB), widely mirrored and carries the *difficult* and *truncated* flags used by the metrics, and its 4,952 images supply enough source frames for disjoint pool, development and test splits. Both detectors are COCO-trained and use VOC purely as an evaluation source through a 20-class mapping.
</details>

<details>
<summary><b>Why is the decoding tail kept in FP32, and why UINT8 activations?</b></summary>

The decoder after the last prediction convolutions (sigmoids, concatenations, box decoding) is cheap and numerically fragile, and keeping it in floating point is common deployment practice. UINT8 activations with INT8 weights (U8S8) map to the fast VNNI kernels of x86 CPUs: in our measurement the INT8 YOLOX-Tiny ran about 3.3× faster than FP32 on one core.
</details>

<details>
<summary><b>Can I use the released calibration sets with TensorRT, OpenVINO or LiteRT?</b></summary>

Yes. Every record in `results/runs.jsonl` lists its calibration frames as VOC ids with condition strings, and `scenecalib.scenarios.degrade` regenerates the exact rendering, so the same 64 frames can feed any toolchain's calibrator.
</details>

<details>
<summary><b>What does "matched seeds" mean?</b></summary>

A seed fixes the candidate subset (75 % of the pool source frames) and the random stream of the selector. Two methods are compared only on the seeds they share, so differences reflect the selection strategy rather than a lucky subset. The report tools apply this rule to every table.
</details>

## Roadmap

- [ ] Real adverse-condition sources (for example ACDC, BDD100K night and Foggy Cityscapes) next to the synthetic suite
- [ ] Further runtimes: TensorRT, OpenVINO and LiteRT
- [ ] Percentile and entropy calibration on the full benchmark grid
- [ ] More edge detectors and dense-prediction models
- [ ] Per-channel activation ranges and mixed precision

## Citation

If SceneCalib or Scenario-Balanced Calibration is useful in your work, please cite:

```bibtex
@misc{zhang2026sbc,
  title  = {Scenario-Balanced Calibration for Post-Training Quantization of Edge Perception Models},
  author = {Zhang, Fengyuan and Shang, Wenbin},
  year   = {2026},
  note   = {Preprint}
}

@software{zhang2026scenecalib,
  title   = {{SceneCalib}: A Scenario-Stratified Benchmark for Calibration-Set Selection in {INT8}
             Post-Training Quantization of Edge Perception Models},
  author  = {Zhang, Fengyuan and Shang, Wenbin},
  year    = {2026},
  version = {1.0.0}
}
```

GitHub's *Cite this repository* button reads [`CITATION.cff`](CITATION.cff).

## License

The code is released under the [MIT License](LICENSE). Third-party material keeps its own terms:

| Component | Terms | In this repository |
|:--|:--|:--|
| PASCAL VOC2007 images and annotations | VOC terms of use | not redistributed; downloaded by `scripts/download_data.sh` |
| YOLOX-Tiny weights (Megvii) | Apache-2.0 | not redistributed; downloaded from the official release |
| YOLOv8n weights and exporter (Ultralytics) | AGPL-3.0 | not redistributed; `scripts/export_yolov8n.py` invokes the user's installation |
| ONNX Runtime, ONNX, OpenCV, NumPy | MIT, Apache-2.0, Apache-2.0, BSD-3-Clause | installed as dependencies |

## Acknowledgments

SceneCalib builds on PASCAL VOC, YOLOX, Ultralytics YOLOv8 and ONNX Runtime. The scenario suite follows the corruption-benchmark methodology of ImageNet-C and of the Pascal-C, COCO-C and Cityscapes-C robustness benchmarks.

## Contact

**Fengyuan Zhang** · fz2240@nyu.edu. Questions, issues and leaderboard submissions are welcome through GitHub issues and pull requests.
