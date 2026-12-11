"""SceneCalib: a scenario-stratified benchmark for calibration-set selection in INT8
post-training quantization of edge perception models.

The package bundles the benchmark protocol (frozen splits, scenario suite, metrics), a
resumable runner around ONNX Runtime static quantization, ten calibration-set selectors
including the reference method Scenario-Balanced Calibration (SBC), and the reporting
tools that regenerate the leaderboard from released run records.
"""
from .scenarios import (CALIBRATION_CONDITIONS, CONDITION_GROUP, GROUPS, TEST_CONDITIONS, condition_code,
                        degrade)
from .selectors import SELECTORS, SelectionContext, register

__version__ = "1.0.0"
__all__ = ["Benchmark", "CALIBRATION_CONDITIONS", "CONDITION_GROUP", "GROUPS", "SELECTORS", "SelectionContext",
           "TEST_CONDITIONS", "condition_code", "degrade", "register", "__version__"]


def __getattr__(name):  # lazy import keeps `import scenecalib` free of ONNX Runtime start-up cost
    if name == "Benchmark":
        from .bench import Benchmark
        return Benchmark
    raise AttributeError(f"module 'scenecalib' has no attribute {name!r}")
