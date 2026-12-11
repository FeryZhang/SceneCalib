"""Selector protocol, replay of the released calibration sets and the quantization path.

No data download is required: the replay rebuilds every candidate pool from the frozen split file
and the shipped sensitivity probes, then re-runs the selector with the seed of each released run.
"""
import json

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from scenecalib.data import RELEASED_RUNS, REPO_ROOT, load_reference, load_runs, load_splits
from scenecalib.detectors import ort_session
from scenecalib.quant import RangeProbe, quantize
from scenecalib.scenarios import CALIBRATION_CONDITIONS
from scenecalib.selectors import (SELECTORS, SelectionContext, largest_remainder, resolve_selector, sbc_quotas,
                                  signature_features, validate_selection, verify_selection)

SENSITIVITY = dict(zip(CALIBRATION_CONDITIONS, [0.017, 0.043, 0.061, 0.101, 0.018, 0.100]))
BENCHMARK_DIR = REPO_ROOT / "benchmark"
RUNS = load_runs(RELEASED_RUNS)


def _context(seed=0, n_sources=60, dim=24):
    pool = [f"{i:06d}" for i in range(n_sources)]
    keys = [(i, c) for c in CALIBRATION_CONDITIONS for i in pool]
    features = np.random.default_rng(7).standard_normal((len(keys), dim)).astype(np.float32)
    return SelectionContext.build(keys, pool, seed, SENSITIVITY, features)


# ------------------------------------------------------------------------------------------ protocol
@pytest.mark.parametrize("name", sorted(SELECTORS))
@pytest.mark.parametrize("budget", [6, 16, 32])
def test_selectors_obey_the_protocol(name, budget):
    ctx = _context()
    idx = validate_selection(ctx, SELECTORS[name].fn(ctx, budget), budget)
    assert len({ctx.origin[j] for j in idx}) == budget


@pytest.mark.parametrize("name", sorted(SELECTORS))
def test_selectors_are_deterministic(name):
    a = SELECTORS[name].fn(_context(seed=3), 16)
    b = SELECTORS[name].fn(_context(seed=3), 16)
    assert [int(j) for j in a] == [int(j) for j in b]


def test_quotas():
    assert largest_remainder(np.ones(6), 64).tolist() == [11, 11, 11, 11, 10, 10]
    quotas = sbc_quotas(SENSITIVITY, 64, rho=0.5, gamma=2.0)
    assert quotas.sum() == 64 and quotas[0] == 32 and quotas.tolist() == [32, 2, 5, 13, 0, 12]
    assert sbc_quotas(SENSITIVITY, 64, rho=0.0, gamma=2.0)[0] == 0


def test_validation_rejects_duplicate_sources():
    ctx = _context()
    j = int(ctx.by_scenario[0][0])
    twin = int(next(k for k in ctx.by_scenario[1] if ctx.origin[k] == ctx.origin[j]))
    with pytest.raises(ValueError):
        validate_selection(ctx, [j, twin], 2)


def test_user_selector_from_file(tmp_path):
    path = tmp_path / "mine.py"
    path.write_text("from scenecalib import register\n\n"
                    "@register('LowLightOnly', description='test selector', needs_signatures=False)\n"
                    "def lowlight_only(ctx, budget, **_):\n"
                    "    return list(ctx.by_scenario[1][:budget])\n")
    info = resolve_selector(f"{path}:lowlight_only")
    ctx = _context()
    assert info.name == "LowLightOnly" and len(validate_selection(ctx, info.fn(ctx, 8), 8)) == 8


# ------------------------------------------------------------------------------------------ released runs
def _replay_context(run):
    pool = load_splits()["pool"]
    probe = load_reference("probe", run["model"])
    sensitivity = {c: probe[c]["disagree"] for c in CALIBRATION_CONDITIONS}
    if SELECTORS[run["method"]].needs_signatures:
        path = BENCHMARK_DIR / f"{run['model']}_signatures.npz"
        if not path.exists():
            pytest.skip(f"range signatures of {run['model']} are not shipped; use `scenecalib replay`")
        z = np.load(path)
        return SelectionContext.build([tuple(k) for k in z["keys"]], pool, run["seed"], sensitivity,
                                      signature_features(z["mins"], z["maxs"]))
    keys = [(i, c) for c in CALIBRATION_CONDITIONS for i in pool]
    return SelectionContext.build(keys, pool, run["seed"], sensitivity)


def test_release_is_complete():
    assert len(RUNS) == 44 and len({r["id"] for r in RUNS}) == 44


@pytest.mark.parametrize("run", RUNS, ids=lambda r: r["id"])
def test_released_calibration_sets_replay(run):
    """Random-family sets must be re-derived identically; greedy sets must be valid greedy traces
    (identical up to exact floating-point ties of the greedy criterion)."""
    ctx = _replay_context(run)
    index = {(str(i), str(c)): j for j, (i, c) in enumerate(ctx.keys)}
    rows = [index[(i, c)] for i, c in run["items"]]
    status = verify_selection(ctx, run["method"], rows, run["N"], **(run.get("kw") or {}))
    allowed = ("identical", "equivalent") if SELECTORS[run["method"]].needs_signatures else ("identical",)
    assert status in allowed


def test_trace_check_rejects_a_swapped_frame():
    ctx = _context()
    rows = [int(j) for j in SELECTORS["SBC"].fn(ctx, 16)]
    clean_rows = [j for j in ctx.by_scenario[0] if j not in rows and ctx.origin[j] not in {ctx.origin[r] for r in rows}]
    tampered = [clean_rows[-1]] + rows[1:]
    assert verify_selection(_context(), "SBC", rows, 16) == "identical"
    assert verify_selection(_context(), "SBC", tampered, 16) == "different"


# ------------------------------------------------------------------------------------------ quantization
def _tiny_onnx(path):
    rng = np.random.default_rng(0)
    weights = [numpy_helper.from_array((0.3 * rng.standard_normal((8, 3, 3, 3))).astype(np.float32), "w1"),
               numpy_helper.from_array(np.zeros(8, np.float32), "b1"),
               numpy_helper.from_array((0.3 * rng.standard_normal((4, 8, 1, 1))).astype(np.float32), "w2"),
               numpy_helper.from_array(np.zeros(4, np.float32), "b2")]
    nodes = [helper.make_node("Conv", ["images", "w1", "b1"], ["c1"], name="conv1", pads=[1, 1, 1, 1]),
             helper.make_node("Relu", ["c1"], ["r1"], name="relu1"),
             helper.make_node("Conv", ["r1", "w2", "b2"], ["output"], name="conv2")]
    graph = helper.make_graph(nodes, "tiny", [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 16, 16])],
                              [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4, 16, 16])], weights)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, str(path))


def test_quantization_and_range_signatures(tmp_path):
    fp32, int8 = tmp_path / "tiny.onnx", tmp_path / "tiny_int8.onnx"
    _tiny_onnx(fp32)
    rng = np.random.default_rng(1)
    inputs = [rng.random((1, 3, 16, 16)).astype(np.float32) for _ in range(8)]
    quantize(fp32, range(8), inputs.__getitem__, int8)
    assert any(n.op_type == "QuantizeLinear" for n in onnx.load(str(int8)).graph.node)
    y32 = ort_session(fp32).run(None, {"images": inputs[0]})[0]
    y8 = ort_session(int8).run(None, {"images": inputs[0]})[0]
    assert np.abs(y32 - y8).max() < 0.1 * np.abs(y32).max()
    probe = RangeProbe(fp32, tmp_path / "augmented.onnx")
    lo, hi = probe(inputs[0])
    assert len(probe.tensors) == len(lo) == len(hi) > 0 and np.all(lo <= hi)
