"""Leaderboards, docs/RESULTS.md, CSV exports and figures from released run records."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np

from .data import BENCHMARK_FILE, RELEASED_RUNS, REPO_ROOT, load_benchmark, load_runs
from .scenarios import CALIBRATION_CONDITIONS, CONDITION_GROUP, GROUPS, TEST_CONDITIONS, condition_code
from .selectors import SELECTORS

MODEL_LABEL = {"yolov8n": "YOLOv8n", "yolox_tiny": "YOLOX-Tiny"}
MAIN = ("CR", "MR", "US", "HF", "AC", "SBC")
ABLATION = ("CR", "US", "HF", "AC", "SA", "SBC-U", "SBC-KC", "SBC-NF", "SBC")
BUDGET = ("CR", "US", "SBC")
FULL_NAME = {"CR": "Clean-Random", "MR": "Mixed-Random", "US": "Uniform-Scenario", "HF": "Hard-First",
             "AC": "Activation-Coverage", "SBC": "Scenario-Balanced", "SA": "SBC quotas, random frames",
             "SBC-U": "uniform quotas, facility location", "SBC-KC": "SBC quotas, k-center",
             "SBC-NF": "SBC without clean floor"}
KEYS = ("clean", "seen", "heldout_sev", "heldout_type", "combo", "mean", "worst", "gap_mean", "gap_worst",
        "rec_person", "rec_small", "rec_trunc", "map5095")
MINUS = "−"
START, END = "<!-- scenecalib:leaderboard:start -->", "<!-- scenecalib:leaderboard:end -->"

#: Chart themes: chart surfaces, inks and the validated categorical order of the reference data-viz palette.
THEMES = {
    "light": {"surface": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e7e7e7", "axis": "#c2c2c2",
              "series": ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
              "muted": "#9a9a9a", "neg": "#ec4647", "mid": "#efefef", "pos": "#257de0"},
    "dark": {"surface": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#303030", "axis": "#474747",
             "series": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
             "muted": "#7a7a7a", "neg": "#eb6263", "mid": "#383838", "pos": "#338ced"},
}
#: Entity -> categorical slot. Colour follows the method, never its rank.
METHOD_SLOT = {"SBC": 0, "CR": 1, "US": 2}
LABEL_OFFSET = {"CR": (-8, 8, "right"), "MR": (8, -10, "left"), "US": (8, 8, "left"), "HF": (8, 8, "left"),
                "AC": (-8, -10, "right"), "SBC": (10, 6, "left")}


# -------------------------------------------------------------------------------------------- aggregation
def load_fp32(benchmark, model):
    return load_benchmark(benchmark)["fp32_test"][model]


def run_summary(metrics, fp32) -> dict:
    """Group means, mean/worst over the 15 conditions, INT8 - FP32 gaps and degraded-condition recalls."""
    m = {c: metrics[c]["map50"] for c in TEST_CONDITIONS}
    out = {g: float(np.mean([m[c] for c in TEST_CONDITIONS if CONDITION_GROUP[c] == g])) for g in GROUPS}
    out["mean"], out["worst"] = float(np.mean(list(m.values()))), float(min(m.values()))
    gaps = [m[c] - fp32[c]["map50"] for c in TEST_CONDITIONS]
    out["gap_mean"], out["gap_worst"] = float(np.mean(gaps)), float(min(gaps))
    degraded = [c for c in TEST_CONDITIONS if c != "clean"]
    for k in ("rec_person", "rec_small", "rec_trunc"):
        out[k] = float(np.nanmean([metrics[c][k] for c in degraded]))
    out["map5095"] = float(np.mean([metrics[c]["map5095"] for c in TEST_CONDITIONS]))
    return out


def aggregate(runs, fp32) -> dict:
    """Mean and population standard deviation over seeds of every summary key."""
    S = [run_summary(r["metrics"], fp32) for r in runs]
    out = {k: (float(np.mean([s[k] for s in S])), float(np.std([s[k] for s in S]))) for k in KEYS}
    out["n"], out["seeds"] = len(S), sorted(r["seed"] for r in runs)
    out["t_quant"] = float(np.mean([r["t_quant"] for r in runs]))
    out["t_select"] = float(np.mean([r["t_select"] for r in runs]))
    return out


def pick(runs, model, method, N=64, calib="minmax", seeds=None):
    return [r for r in runs if r["model"] == model and r["method"] == method and r["N"] == N
            and r["calib"] == calib and (seeds is None or r["seed"] in seeds)]


def grid_rows(runs, fp32, model, methods, budgets=(64,), calib="minmax"):
    """Aggregates on the seeds shared by every (method, budget) cell -> (seeds, {(method, N): aggregate})."""
    cells = [(m, n) for m in methods for n in budgets if pick(runs, model, m, n, calib)]
    if not cells:
        return [], {}
    seeds = sorted(set.intersection(*({r["seed"] for r in pick(runs, model, m, n, calib)} for m, n in cells)))
    if not seeds:
        return [], {}
    return seeds, {(m, n): aggregate(pick(runs, model, m, n, calib, seeds), fp32) for m, n in cells}


def main_rows(runs, fp32, model, methods=MAIN, budget=64):
    seeds, rows = grid_rows(runs, fp32, model, methods, (budget,))
    return seeds, {m: a for (m, _), a in rows.items()}


# -------------------------------------------------------------------------------------------- markdown
def _p(x, d=2):
    return f"{100 * x:.{d}f}".replace("-", MINUS)


def _pm(a, d=2):
    return f"{_p(a[0], d)}<sub>±{100 * a[1]:.{d}f}</sub>"


def _signed(x, d=1):
    return f"{100 * x:+.{d}f}".replace("-", MINUS)


def _md_table(header, align, rows):
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(align) + " |"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def leaderboard_block(runs, fp32s) -> str:
    parts = []
    for model, fp32 in fp32s.items():
        seeds, rows = main_rows(runs, fp32, model)
        if not rows:
            continue
        best = {k: max(a[k][0] for a in rows.values()) for k in KEYS}
        F = run_summary(fp32, fp32)

        def cell(m, k, pm=False):
            text = _pm(rows[m][k]) if pm else _p(rows[m][k][0])
            return f"**{text}**" if rows[m][k][0] >= best[k] - 1e-12 else text

        body = [["", "*FP32 reference*", *(f"*{_p(F[k])}*" for k in ("clean", "seen", "heldout_sev", "heldout_type",
                                                                      "combo", "mean", "worst")), "", ""]]
        for rank, m in enumerate(sorted(rows, key=lambda m: -rows[m]["mean"][0]), 1):
            name = f"**SBC** · {FULL_NAME[m]} ★" if m == "SBC" else f"{m} · {FULL_NAME[m]}"
            body.append([rank, name, *(cell(m, k) for k in ("clean", "seen", "heldout_sev", "heldout_type", "combo")),
                         cell(m, "mean", True), cell(m, "worst", True), cell(m, "gap_mean"), cell(m, "gap_worst")])
        parts.append(f"**{MODEL_LABEL[model]}** · N = 64 · MinMax · seeds {', '.join(map(str, seeds))}\n\n" + _md_table(
            ["#", "Method", "Clean", "Seen", "H-sev.", "H-type", "Comp.", "Mean (15)", "Worst", "Δ mean", "Δ worst"],
            [":-:", ":--"] + ["--:"] * 9, body))
    parts.append("<sub>mAP50 (%) on the 200-frame test split. Clean · Seen (severity 3) · Held-out severity · "
                 "Held-out type · Compound are group means; Mean and Worst run over all 15 conditions "
                 "(mean ± std over seeds); Δ = INT8 − FP32 in points. Bold: best INT8 entry per column. "
                 "★ reference method. Generated by <code>scenecalib report</code>.</sub>")
    return "\n\n".join(parts)


def update_readme(path, block):
    path = Path(path)
    text = path.read_text()
    if START not in text or END not in text:
        raise ValueError(f"{path} has no {START} ... {END} block")
    pattern = re.compile(re.escape(START) + r".*?" + re.escape(END), re.S)
    path.write_text(pattern.sub(lambda _: f"{START}\n{block}\n{END}", text))


def results_markdown(runs, fp32s, benchmark) -> str:
    doc = load_benchmark(benchmark)
    out = ["# SceneCalib-VOC v1 · full results", "",
           f"> Generated by `scenecalib report` from **{len(runs)} run records** and the frozen benchmark definition "
           f"`{Path(benchmark).name}`. Accuracies are mAP<sub>50</sub> in %, Δ is INT8 − FP32 in "
           "mAP<sub>50</sub> points, ± is the population standard deviation over seeds, and methods are always "
           "compared on matched seeds.", "",
           "**Contents** · [1 Main results](#1-main-results) · [2 Per-condition gaps](#2-per-condition-gaps) · "
           "[3 Ablation](#3-ablation) · [4 Budget sweep](#4-budget-sweep) · "
           "[5 Calibration-set composition](#5-calibration-set-composition) · [6 Sensitivity probe](#6-sensitivity-probe) · "
           "[7 Development-split tuning](#7-development-split-tuning) · [8 Run inventory](#8-run-inventory)", ""]

    out += ["## 1. Main results", ""]
    groups = ("clean", "seen", "heldout_sev", "heldout_type", "combo")
    for model, fp32 in fp32s.items():
        seeds, rows = main_rows(runs, fp32, model)
        if not rows:
            continue
        F = run_summary(fp32, fp32)
        body = [["*FP32*", *(_p(F[k]) for k in groups + ("mean", "worst")), "", "",
                 *(_p(F[k], 1) for k in ("rec_person", "rec_small", "rec_trunc")), _p(F["map5095"])]]
        for m in sorted(rows, key=lambda m: -rows[m]["mean"][0]):
            a = rows[m]
            body.append([f"**{m}**" if m == "SBC" else m, *(_p(a[k][0]) for k in groups), _pm(a["mean"]),
                         _pm(a["worst"]), _pm(a["gap_mean"]), _pm(a["gap_worst"]),
                         *(_p(a[k][0], 1) for k in ("rec_person", "rec_small", "rec_trunc")), _p(a["map5095"][0])])
        out += [f"### {MODEL_LABEL[model]} · N = 64 · MinMax · seeds {', '.join(map(str, seeds))}", "",
                _md_table(["Method", "Clean", "Seen", "H-sev.", "H-type", "Comp.", "Mean (15)", "Worst", "Δ mean",
                           "Δ worst", "Rec. person", "Rec. small", "Rec. trunc.", "mAP50:95"],
                          [":--"] + ["--:"] * 13, body), ""]
    out += ["Recall: fraction of non-difficult objects detected at score ≥ 0.3 and IoU ≥ 0.5, averaged over the 14 "
            "degraded conditions (small = box area below 1% of the image). mAP50:95 is averaged over all 15 conditions.", ""]

    out += ["## 2. Per-condition gaps", "",
            "INT8 − FP32 mAP<sub>50</sub> in points, mean over the seeds of section 1. First row: FP32 mAP<sub>50</sub> (%).", ""]
    codes = [condition_code(c) for c in TEST_CONDITIONS]
    for model, fp32 in fp32s.items():
        seeds, rows = main_rows(runs, fp32, model)
        if not rows:
            continue
        body = [["*FP32*", *(f"*{100 * fp32[c]['map50']:.1f}*" for c in TEST_CONDITIONS)]]
        for m in MAIN:
            if m in rows:
                rs = pick(runs, model, m, seeds=seeds)
                body.append([m, *(_signed(np.mean([r["metrics"][c]["map50"] - fp32[c]["map50"] for r in rs]))
                                  for c in TEST_CONDITIONS)])
        out += [f"### {MODEL_LABEL[model]}", "", _md_table(["Method", *codes], [":--"] + ["--:"] * len(codes), body), ""]

    model = "yolov8n"
    if model in fp32s:
        seeds, rows = main_rows(runs, fp32s[model], model, ABLATION)
        if rows:
            body = []
            for m in ABLATION:
                if m in rows:
                    a, info = rows[m], SELECTORS[m]
                    body.append([f"**{m}**" if m == "SBC" else m, info.allocation, info.selection, _p(a["clean"][0]),
                                 _pm(a["mean"]), _pm(a["worst"]), _pm(a["gap_mean"]), _pm(a["gap_worst"])])
            out += ["## 3. Ablation", "",
                    f"{MODEL_LABEL[model]}, N = 64, MinMax, every row on the matched seeds {', '.join(map(str, seeds))}.", "",
                    _md_table(["Variant", "Allocation", "Within-scenario selection", "Clean", "Mean (15)", "Worst",
                               "Δ mean", "Δ worst"], [":--", ":--", ":--"] + ["--:"] * 5, body), ""]
        seeds, rows = grid_rows(runs, fp32s[model], model, BUDGET, (16, 64, 128))
        if rows:
            body = [[m, n, _p(a["mean"][0]), _p(a["worst"][0]), _p(a["gap_mean"][0]), _p(a["gap_worst"][0]),
                     _p(a["clean"][0])] for (m, n), a in sorted(rows.items(), key=lambda kv: (BUDGET.index(kv[0][0]), kv[0][1]))]
            out += ["## 4. Budget sweep", "",
                    f"{MODEL_LABEL[model]}, MinMax, seed {', '.join(map(str, seeds))}: the seed shared by every budget.", "",
                    _md_table(["Method", "N", "Mean (15)", "Worst", "Δ mean", "Δ worst", "Clean"],
                              [":--"] + ["--:"] * 6, body), ""]

    out += ["## 5. Calibration-set composition", "", "Frames per calibration scenario at N = 64, mean over seeds.", ""]
    scen_codes = [condition_code(c) for c in CALIBRATION_CONDITIONS]
    for model in fp32s:
        body = []
        for m in MAIN + tuple(m for m in ABLATION if m not in MAIN):
            rs = pick(runs, model, m)
            if rs:
                counts = [np.mean([sum(1 for it in r["items"] if it[1] == c) for r in rs]) for c in CALIBRATION_CONDITIONS]
                body.append([m, len(rs), *(f"{v:.1f}".rstrip("0").rstrip(".") for v in counts)])
        out += [f"### {MODEL_LABEL[model]}", "",
                _md_table(["Method", "Seeds", *scen_codes], [":--"] + ["--:"] * (1 + len(scen_codes)), body), ""]

    out += ["## 6. Sensitivity probe", "",
            "Label-free disagreement D<sub>s</sub> = 1 − mAP<sub>50</sub> of INT8 detections against FP32 detections "
            "(score ≥ 0.3) on the development split; the probe model is calibrated on 64 random clean pool frames. "
            "Labelled development mAP<sub>50</sub> is shown for reference.", ""]
    for model in fp32s:
        prb = doc.get("probe", {}).get(model)
        if prb:
            body = [[condition_code(c), f"{100 * prb[c]['disagree']:.2f}", f"{100 * prb[c]['map_fp']:.2f}",
                     f"{100 * prb[c]['map_q']:.2f}", _signed(-prb[c]["drop"], 2)] for c in CALIBRATION_CONDITIONS]
            out += [f"### {MODEL_LABEL[model]}", "", _md_table(["Scenario", "D_s (%)", "Dev FP32", "Dev INT8", "Δ"],
                                                                [":--"] + ["--:"] * 4, body), ""]

    tune = doc.get("tune", {}).get("yolov8n")
    if tune:
        best = (tune["best"]["rho"], tune["best"]["gamma"])
        body = [[g["rho"], g["gamma"], _p(g["mean"]), _p(g["worst"]), "✓" if (g["rho"], g["gamma"]) == best else ""]
                for g in tune["grid"].values()]
        out += ["## 7. Development-split tuning", "",
                "SBC hyperparameters selected on the YOLOv8n development split by mean mAP<sub>50</sub> over the six "
                "calibration scenarios, then reused unchanged for YOLOX-Tiny and every budget.", "",
                _md_table(["ρ", "γ", "Dev mean", "Dev worst", "Selected"], ["--:", "--:", "--:", "--:", ":-:"], body), ""]

    body = []
    for r in sorted(runs, key=lambda r: (r["model"], r["N"], r["method"], r["seed"])):
        maps = [v["map50"] for v in r["metrics"].values()]
        body.append([f"`{r['id']}`", MODEL_LABEL.get(r["model"], r["model"]), r["method"], r["N"], r["seed"],
                     r["calib"], _p(np.mean(maps)), _p(min(maps)), f"{r['t_select']:.2f}", f"{r['t_quant']:.1f}",
                     f"{r['t_infer']:.0f}"])
    out += ["## 8. Run inventory", "",
            "Wall times in seconds on one CPU core (Intel Xeon at 2.1 GHz with AVX-512 VNNI); evaluation covers "
            "15 conditions × 200 frames.", "",
            _md_table(["Run record", "Model", "Method", "N", "Seed", "Calib.", "Mean", "Worst", "Select", "Quantize",
                       "Evaluate"], [":--", ":--", ":--", "--:", "--:", ":--"] + ["--:"] * 5, body), ""]
    return "\n".join(out)


# -------------------------------------------------------------------------------------------- csv
def write_leaderboard_csv(runs, fp32s, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "table", "method", "N", "seeds", *[f"{k}{s}" for k in KEYS for s in ("", "_std")]])
        for model, fp32 in fp32s.items():
            for table, methods, budgets in (("main", MAIN, (64,)), ("ablation", ABLATION, (64,)),
                                            ("budget", BUDGET, (16, 64, 128))):
                if table != "main" and model != "yolov8n":
                    continue
                seeds, rows = grid_rows(runs, fp32, model, methods, budgets)
                for (m, n), a in rows.items():
                    w.writerow([model, table, m, n, " ".join(map(str, seeds)),
                                *[round(100 * a[k][i], 4) for k in KEYS for i in (0, 1)]])


# -------------------------------------------------------------------------------------------- figures
def mpl_theme(theme="light"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = THEMES[theme]
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9.5, "axes.titleweight": "bold",
        "axes.labelsize": 8.5, "xtick.labelsize": 7.8, "ytick.labelsize": 7.8, "legend.fontsize": 7.8,
        "axes.facecolor": t["surface"], "figure.facecolor": t["surface"], "savefig.facecolor": t["surface"],
        "axes.edgecolor": t["axis"], "axes.linewidth": 0.8, "axes.labelcolor": t["ink2"], "axes.titlecolor": t["ink"],
        "xtick.color": t["axis"], "ytick.color": t["axis"], "xtick.labelcolor": t["ink2"],
        "ytick.labelcolor": t["ink2"], "text.color": t["ink"], "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": t["grid"], "grid.linewidth": 0.7, "legend.frameon": False, "figure.dpi": 100,
        "savefig.dpi": 220})
    return plt, t


def _models_with_runs(runs, fp32s):
    return [m for m in fp32s if main_rows(runs, fp32s[m], m)[1]]


def fig_leaderboard(runs, fp32s, path, theme="light"):
    """Mean versus worst-condition accuracy per method (up and to the right is better)."""
    plt, t = mpl_theme(theme)
    models = _models_with_runs(runs, fp32s)
    fig, axs = plt.subplots(1, len(models), figsize=(4.1 * len(models), 3.3), squeeze=False)
    for ax, model in zip(axs[0], models):
        seeds, rows = main_rows(runs, fp32s[model], model)
        for m, a in rows.items():
            hero = m == "SBC"
            x, y = 100 * a["mean"][0], 100 * a["worst"][0]
            color = t["series"][0] if hero else t["muted"]
            ax.errorbar(x, y, xerr=100 * a["mean"][1], yerr=100 * a["worst"][1], fmt="none", ecolor=color,
                        elinewidth=1.1, capsize=0, zorder=2)
            ax.scatter([x], [y], s=190 if hero else 58, marker="*" if hero else "o", color=color,
                       edgecolors=t["surface"], linewidths=1.5, zorder=3)
            dx, dy, ha = LABEL_OFFSET.get(m, (8, 8, "left"))
            ax.annotate(m, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va="center",
                        fontsize=8.8 if hero else 8.0, color=t["ink"] if hero else t["ink2"],
                        fontweight="bold" if hero else "normal")
        ax.set_title(f"{MODEL_LABEL[model]} · seeds {', '.join(map(str, seeds))}", loc="left")
        ax.set_xlabel("mean mAP$_{50}$ over 15 conditions (%)")
        ax.set_ylabel("worst-condition mAP$_{50}$ (%)")
        ax.grid(True)
        ax.set_axisbelow(True)
        ax.margins(x=0.22, y=0.22)
    fig.tight_layout()
    fig.text(0.01, -0.03, "INT8, N = 64, MinMax. Mean ± std over seeds; up and to the right is better. "
                          "★ SBC (reference method), grey: baselines.", fontsize=7.4, color=t["ink2"])
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_heatmap(runs, fp32s, path, theme="light"):
    """INT8 - FP32 mAP50 per test condition and method."""
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.transforms import blended_transform_factory
    plt, t = mpl_theme(theme)
    models = _models_with_runs(runs, fp32s)
    cmap = LinearSegmentedColormap.from_list("gap", [t["neg"], t["mid"], t["pos"]])
    lim = 5.0
    fig, axs = plt.subplots(1, len(models), figsize=(3.25 * len(models) + 1.2, 4.9), squeeze=False)
    codes = [condition_code(c) for c in TEST_CONDITIONS]
    image = None
    for k, (ax, model) in enumerate(zip(axs[0], models)):
        seeds, rows = main_rows(runs, fp32s[model], model)
        methods = [m for m in MAIN if m in rows]
        A = np.array([[100 * np.mean([r["metrics"][c]["map50"] - fp32s[model][c]["map50"]
                                      for r in pick(runs, model, m, seeds=seeds)]) for m in methods]
                      for c in TEST_CONDITIONS])
        image = ax.imshow(A, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(len(methods)), methods)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(codes)), codes if k == 0 else [])
        for i in range(A.shape[0]):
            for j in range(A.shape[1]):
                light_text = theme == "dark" or abs(A[i, j]) > 0.62 * lim
                ax.text(j, i, f"{A[i, j]:+.1f}".replace("-", MINUS), ha="center", va="center", fontsize=7.0,
                        color="#ffffff" if light_text else t["ink"])
        for y in (0.5, 5.5, 8.5, 12.5):
            ax.axhline(y, color=t["surface"], lw=2.4)
        for x in range(1, len(methods)):
            ax.axvline(x - 0.5, color=t["surface"], lw=1.0)
        ax.set_title(f"{MODEL_LABEL[model]} · seeds {', '.join(map(str, seeds))}", loc="left", pad=24)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        if k == 0:
            tr = blended_transform_factory(ax.transAxes, ax.transData)
            for label, (a0, a1) in (("seen", (1, 5)), ("held-out sev.", (6, 8)), ("held-out type", (9, 12)),
                                    ("compound", (13, 14))):
                ax.plot([-0.335, -0.335], [a0 - 0.38, a1 + 0.38], transform=tr, color=t["axis"], lw=1.0, clip_on=False)
                ax.text(-0.375, (a0 + a1) / 2, label, transform=tr, rotation=90, ha="center", va="center",
                        fontsize=6.8, color=t["ink2"], clip_on=False)
    bar = fig.colorbar(image, ax=list(axs[0]), fraction=0.045, pad=0.03)
    bar.set_label("INT8 − FP32 mAP$_{50}$ (points)", color=t["ink2"])
    bar.outline.set_visible(False)
    bar.ax.tick_params(color=t["axis"], labelcolor=t["ink2"])
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_composition(runs, fp32s, path, theme="light"):
    """Scenario composition of the N = 64 calibration sets."""
    plt, t = mpl_theme(theme)
    models = _models_with_runs(runs, fp32s)
    fig, axs = plt.subplots(1, len(models), figsize=(3.8 * len(models), 3.0), sharey=True, squeeze=False)
    for ax, model in zip(axs[0], models):
        seeds, rows = main_rows(runs, fp32s[model], model)
        methods = [m for m in MAIN if m in rows]
        bottom = np.zeros(len(methods))
        for s, c in enumerate(CALIBRATION_CONDITIONS):
            v = np.array([np.mean([sum(1 for it in r["items"] if it[1] == c) for r in pick(runs, model, m, seeds=seeds)])
                          for m in methods])
            ax.bar(range(len(methods)), v, bottom=bottom, width=0.66, color=t["series"][s], edgecolor=t["surface"],
                   linewidth=1.2, label=condition_code(c))
            bottom += v
        ax.set_xticks(range(len(methods)), methods)
        ax.set_ylim(0, 64)
        ax.set_yticks([0, 16, 32, 48, 64])
        ax.set_title(f"{MODEL_LABEL[model]} · N = 64 · seeds {', '.join(map(str, seeds))}", loc="left")
        ax.grid(True, axis="y")
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", length=0)
    axs[0][0].set_ylabel("frames per calibration scenario")
    handles, labels = axs[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, bbox_to_anchor=(0.5, -0.02), labelcolor=t["ink2"],
               handlelength=1.0, columnspacing=1.4)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_budget(runs, fp32s, path, theme="light", model="yolov8n"):
    """INT8 accuracy loss versus calibration budget on the seed shared by every budget."""
    plt, t = mpl_theme(theme)
    seeds, rows = grid_rows(runs, fp32s[model], model, BUDGET, (16, 64, 128))
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 2.9))
    for ax, key, title in ((axs[0], "gap_mean", "Mean loss over 15 conditions"),
                           (axs[1], "gap_worst", "Loss on the worst-hit condition")):
        for m in BUDGET:
            budgets = sorted(n for (mm, n) in rows if mm == m)
            if not budgets:
                continue
            ys = [-100 * rows[(m, n)][key][0] for n in budgets]
            ax.plot(budgets, ys, "-o", color=t["series"][METHOD_SLOT[m]], lw=1.9, ms=6.5, mec=t["surface"], mew=1.2,
                    zorder=3)
            ax.annotate(m, (budgets[-1], ys[-1]), xytext=(8, 0), textcoords="offset points", va="center",
                        fontsize=8.2, color=t["ink"], fontweight="bold" if m == "SBC" else "normal")
        ax.set_xscale("log", base=2)
        ax.set_xticks([16, 64, 128], ["16", "64", "128"])
        ax.minorticks_off()
        ax.set_xlim(12, 200)
        ax.set_title(title, loc="left")
        ax.set_xlabel("calibration budget N (frames)")
        ax.grid(True, axis="y")
        ax.set_axisbelow(True)
    axs[0].set_ylabel("INT8 loss vs FP32 (mAP$_{50}$ points)")
    handles = [plt.Line2D([], [], color=t["series"][METHOD_SLOT[m]], marker="o", lw=1.9, ms=6.5,
                          label=f"{m} · {FULL_NAME[m]}") for m in BUDGET]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), labelcolor=t["ink2"])
    fig.tight_layout(rect=(0, 0.09, 1, 0.95))
    fig.text(0.01, 0.985, f"{MODEL_LABEL[model]} · MinMax · seed {', '.join(map(str, seeds))} at every budget · "
             "lower is better", fontsize=7.6, color=t["ink2"], va="top")
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def write_report(results=None, benchmark=None, out=None, csv_path=None, readme=None, figures=None,
                 themes=("light",)):
    """Regenerate docs/RESULTS.md, the leaderboard CSV, the README leaderboard block and the figures.

    ``results``: run-record sources (JSON-lines files, JSON files or directories); default: the released runs.
    """
    released = not results
    sources = [results] if isinstance(results, (str, Path)) else list(results or [RELEASED_RUNS])
    benchmark = Path(benchmark or BENCHMARK_FILE)
    runs = load_runs(*sources)
    if not runs:
        raise SystemExit(f"no run records found in {', '.join(map(str, sources))}")
    fp32s = {m: load_fp32(benchmark, m) for m in MODEL_LABEL if any(r["model"] == m for r in runs)}
    out = Path(out or REPO_ROOT / "docs" / "RESULTS.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(results_markdown(runs, fp32s, benchmark) + "\n")
    default_csv = REPO_ROOT / "results" / "leaderboard.csv" if released else out.with_name("leaderboard.csv")
    write_leaderboard_csv(runs, fp32s, Path(csv_path or default_csv))
    if readme:
        update_readme(readme, leaderboard_block(runs, fp32s))
    if figures:
        fig_dir = Path(figures)
        fig_dir.mkdir(parents=True, exist_ok=True)
        for theme in themes:
            suffix = "" if theme == "light" else f"-{theme}"
            fig_leaderboard(runs, fp32s, fig_dir / f"leaderboard{suffix}.png", theme)
            fig_heatmap(runs, fp32s, fig_dir / f"gap_heatmap{suffix}.png", theme)
            fig_composition(runs, fp32s, fig_dir / f"composition{suffix}.png", theme)
            if "yolov8n" in fp32s:
                fig_budget(runs, fp32s, fig_dir / f"budget{suffix}.png", theme)
    return out
