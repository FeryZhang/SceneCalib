"""The ``scenecalib`` command-line interface."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .data import RELEASED_RUNS


def _value(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _bench(a, model):
    from .bench import Benchmark
    return Benchmark(model, data_root=a.data_root, model_dir=a.model_dir, work_dir=a.work_dir,
                     results_dir=a.results, threads=a.threads, time_budget=a.time_budget,
                     fresh_references=getattr(a, "fresh_references", False))


def cmd_list(a):
    from .scenarios import CONDITION_GROUP, GROUP_LABEL, TEST_CONDITIONS, condition_code
    from .selectors import SELECTORS
    print("Selectors")
    for s in SELECTORS.values():
        print(f"  {s.name:<7} {s.family:<9} {s.allocation:<36} {s.selection:<18}")
    print("\nTest conditions")
    for c in TEST_CONDITIONS:
        print(f"  {condition_code(c):<8} {c:<21} {GROUP_LABEL[CONDITION_GROUP[c]]}")


def cmd_splits(a):
    from .data import BENCHMARK_FILE, DEFAULT_VOC, VOC, load_splits, make_splits, write_splits
    voc = VOC(a.data_root or DEFAULT_VOC)
    if not voc.available():
        sys.exit(f"VOC2007 not found at {voc.root}: run scripts/download_data.sh or pass --data-root")
    if a.write:
        doc = write_splits(voc)
        print(f"wrote the splits of {BENCHMARK_FILE}:{len(doc['pool'])} pool / {len(doc['dev'])} dev / {len(doc['test'])} test frames")
        return 0
    ok = make_splits(voc.ids()) == load_splits()
    print(f"{voc.root}: {'matches' if ok else 'DOES NOT MATCH'} the frozen SceneCalib-VOC v1 splits")
    return 0 if ok else 1


def cmd_prepare(a):
    for model in a.models:
        bench = _bench(a, model)
        bench.prepare(tune=a.tune)
        print(f"{model}: references ready in {bench.work}")


def cmd_run(a):
    params = {k: _value(v) for k, v in (p.split("=", 1) for p in a.param)}
    bench = _bench(a, a.model)
    for budget in a.budgets:
        for seed in a.seeds:
            bench.run(a.selector, budget, seed, a.calibrator, overwrite=a.overwrite, tag=a.tag, **params)


def cmd_suite(a):
    from .bench import paper_plan
    plan = paper_plan()
    benches = {}
    for model, *_ in plan:
        if model not in benches:
            benches[model] = _bench(a, model)
            benches[model].prepare()
    for model, selector, budget, seed, calibrator in plan:
        benches[model].run(selector, budget, seed, calibrator)
    print(f"suite complete: {len(plan)} run records in {benches[plan[0][0]].results_dir}")


def _records(a):
    from .data import load_runs
    records = load_runs(*a.runs)
    if a.id:
        records = [r for r in records if r["id"] in set(a.id)]
    if not records:
        sys.exit("no matching run records")
    return records


def cmd_replay(a):
    benches, counts = {}, {}
    for run in _records(a):
        bench = benches.setdefault(run["model"], _bench(a, run["model"]))
        try:
            status = bench.replay(run)
        except FileNotFoundError as e:   # signature-based selectors need the detector to compute signatures
            status = "skipped"
            print(f"{status:<11} {run['id']}  ({e})")
        else:
            print(f"{status.upper() if status == 'different' else status:<11} {run['id']}")
        counts[status] = counts.get(status, 0) + 1
    print(" · ".join(f"{v} {k}" for k, v in counts.items()))
    return 1 if counts.get("different") else 0


def cmd_reproduce(a):
    from .scenarios import condition_code
    benches = {}
    for run in _records(a):
        print(run["id"])
        bench = benches.setdefault(run["model"], _bench(a, run["model"]))
        for c, old, new in bench.reproduce(run, a.conditions):
            print(f"  {condition_code(c):<8} released {100 * old:6.2f}  reproduced {100 * new:6.2f}  "
                  f"difference {100 * (new - old):+.2f}")


def cmd_report(a):
    from .report import write_report
    out = write_report(results=a.results, benchmark=a.benchmark, out=a.out, csv_path=a.csv,
                       readme=a.readme, figures=a.figures)
    print(f"wrote {out}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="scenecalib", description="SceneCalib: scenario-stratified calibration "
                                     "benchmark for INT8 post-training quantization of edge perception models.")
    parser.add_argument("--version", action="version", version=f"scenecalib {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data-root", help="VOC2007 directory (default: data/VOCdevkit/VOC2007)")
    common.add_argument("--model-dir", help="directory holding the ONNX detectors (default: models/)")
    common.add_argument("--work-dir", help="cache directory (default: .cache/)")
    common.add_argument("--results", help="directory for new run records (default: runs/)")
    common.add_argument("--threads", type=int, default=1, help="ONNX Runtime intra-op threads (benchmark: 1)")
    common.add_argument("--time-budget", type=float, help="stop cleanly before this many seconds; re-run to resume")
    sub = parser.add_subparsers(dest="command", required=True)

    s = sub.add_parser("list", help="list the selectors and test conditions")
    s.set_defaults(func=cmd_list)

    s = sub.add_parser("splits", parents=[common], help="check (or --write) the frozen splits against a VOC copy")
    s.add_argument("--write", action="store_true")
    s.set_defaults(func=cmd_splits)

    s = sub.add_parser("prepare", parents=[common], help="FP32 references, range signatures and the probe")
    s.add_argument("--models", nargs="+", default=["yolox_tiny"])
    s.add_argument("--tune", action="store_true", help="also run the development-split (rho, gamma) search")
    s.add_argument("--fresh-references", action="store_true", help="recompute instead of using the references shipped in benchmark/")
    s.set_defaults(func=cmd_prepare)

    s = sub.add_parser("run", parents=[common], help="select, quantize and evaluate")
    s.add_argument("--model", default="yolox_tiny")
    s.add_argument("--selector", default="SBC", help="built-in name, file.py:function or package.module:function")
    s.add_argument("--budget", "--budgets", dest="budgets", nargs="+", type=int, default=[64])
    s.add_argument("--seeds", nargs="+", type=int, default=[0])
    s.add_argument("--calibrator", choices=["minmax", "percentile", "entropy"], default="minmax")
    s.add_argument("--param", action="append", default=[], metavar="KEY=VALUE", help="selector parameter, repeatable")
    s.add_argument("--tag", default="", help="suffix for the run-record name")
    s.add_argument("--overwrite", action="store_true")
    s.add_argument("--fresh-references", action="store_true")
    s.set_defaults(func=cmd_run)

    s = sub.add_parser("suite", parents=[common], help="run the 44-run SceneCalib-VOC v1 plan (resumable)")
    s.set_defaults(func=cmd_suite)

    released = str(RELEASED_RUNS)
    s = sub.add_parser("replay", parents=[common], help="re-derive stored calibration sets and check them")
    s.add_argument("runs", nargs="*", default=[released], help="run-record sources (default: the released runs)")
    s.add_argument("--id", nargs="+", help="only these run ids")
    s.set_defaults(func=cmd_replay)

    s = sub.add_parser("reproduce", parents=[common], help="re-quantize from stored calibration sets and compare")
    s.add_argument("runs", nargs="*", default=[released], help="run-record sources (default: the released runs)")
    s.add_argument("--id", nargs="+", help="only these run ids")
    s.add_argument("--conditions", nargs="+")
    s.set_defaults(func=cmd_reproduce)

    s = sub.add_parser("report", help="leaderboard CSV, docs/RESULTS.md, README block and figures")
    s.add_argument("--results", nargs="+", help="run-record sources (default: the released runs)")
    s.add_argument("--benchmark", help="benchmark definition (default: benchmark/scenecalib_voc_v1.json)")
    s.add_argument("--out")
    s.add_argument("--csv")
    s.add_argument("--readme")
    s.add_argument("--figures")
    s.set_defaults(func=cmd_report)

    a = parser.parse_args(argv)
    from .bench import OutOfTime  # noqa: E402  (keeps `scenecalib --help` fast)
    try:
        return a.func(a) or 0
    except OutOfTime as e:
        print(f"[scenecalib] {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
