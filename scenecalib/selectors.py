"""Calibration-set selectors and the selection protocol.

A selector is a function ``fn(ctx, budget, **params) -> list[int]`` that returns ``budget`` row
indices into ``ctx.keys``; each row is an ``(image_id, scenario)`` candidate. The benchmark requires
``budget`` distinct source frames drawn from the candidate subset of the seed (``ctx.in_pool``), which
:func:`validate_selection` enforces. A selector may use ``ctx.rng`` (seeded by the benchmark),
``ctx.features`` (range signatures) and ``ctx.sensitivity`` (probe disagreement D_s per scenario).

Register a new selector with::

    from scenecalib import register

    @register("MyMethod", description="...", needs_signatures=False)
    def my_method(ctx, budget, **params):
        ...
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .scenarios import CALIBRATION_CONDITIONS

#: SBC hyperparameters selected on the YOLOv8n development split (docs/PROTOCOL.md, section 10).
DEFAULT_RHO, DEFAULT_GAMMA = 0.5, 2.0
#: Fraction of pool source frames that forms the candidate subset of each seed.
CANDIDATE_FRACTION = 0.75


@dataclass(frozen=True)
class SelectorInfo:
    name: str
    fn: Callable
    family: str = "user"
    allocation: str = ""
    selection: str = ""
    description: str = ""
    needs_signatures: bool = True


SELECTORS: dict[str, SelectorInfo] = {}


def register(name, *, family="user", allocation="", selection="", description="", needs_signatures=True):
    """Decorator that adds a selector to the registry under ``name``."""
    def wrap(fn):
        SELECTORS[name] = SelectorInfo(name, fn, family, allocation, selection, description, needs_signatures)
        return fn
    return wrap


@dataclass
class SelectionContext:
    """Everything a selector may see for one seed.

    ``keys``: candidate rows ``(image_id, scenario)``; ``origin[j]``: source frame of row j;
    ``scenario_index[j]``: position of its scenario in ``scenarios``; ``by_scenario[s]``: rows of scenario s
    inside the candidate subset; ``in_pool``: candidate-subset mask; ``rng``: the seeded generator;
    ``features``: range signatures (None if not requested); ``sensitivity``: D_s per scenario.
    """

    keys: list
    sensitivity: dict
    rng: np.random.Generator
    in_pool: np.ndarray
    features: np.ndarray | None = None
    scenarios: tuple = CALIBRATION_CONDITIONS

    def __post_init__(self):
        self.keys = [tuple(k) for k in self.keys]
        self.origin = [k[0] for k in self.keys]
        pos = {s: i for i, s in enumerate(self.scenarios)}
        self.scenario_index = np.array([pos[k[1]] for k in self.keys])
        self.in_pool = np.asarray(self.in_pool, bool)
        self.by_scenario = [np.nonzero(self.in_pool & (self.scenario_index == s))[0]
                            for s in range(len(self.scenarios))]

    @classmethod
    def build(cls, keys, pool, seed, sensitivity, features=None, fraction=CANDIDATE_FRACTION):
        """Protocol: ``rng = default_rng(1000 + seed)``; its first draw picks the candidate subset of the
        pool source frames, and the same generator is handed to the selector."""
        rng = np.random.default_rng(1000 + seed)
        subset = set(rng.choice(pool, int(round(fraction * len(pool))), replace=False))
        in_pool = np.array([k[0] in subset for k in keys])
        return cls(list(keys), dict(sensitivity), rng, in_pool, features)


# ------------------------------------------------------------------------------------------ building blocks
def largest_remainder(weights, total: int) -> np.ndarray:
    """Integer quotas proportional to ``weights`` that sum to ``total`` (Hamilton's method)."""
    w = np.asarray(weights, float)
    w = w / w.sum()
    raw = w * total
    n = np.floor(raw).astype(int)
    for k in np.argsort(-(raw - n), kind="stable")[: total - n.sum()]:
        n[k] += 1
    return n


def sbc_quotas(sensitivity, budget, rho=DEFAULT_RHO, gamma=DEFAULT_GAMMA, scenarios=CALIBRATION_CONDITIONS):
    """Eq. (4): a floor of ceil(rho * N) clean frames; the rest proportional to D_s ** gamma."""
    d = np.array([sensitivity[c] for c in scenarios[1:]], float)
    n_clean = int(np.ceil(rho * budget))
    rest = largest_remainder(np.power(np.maximum(d, 1e-6), gamma), budget - n_clean)
    return np.concatenate([[n_clean], rest]).astype(int)


def signature_features(mins, maxs) -> np.ndarray:
    """Eq. (2): log-magnitude range signature, standardized over the pool, near-constant dimensions dropped."""
    f = np.concatenate([np.log1p(np.maximum(maxs, 0)), np.log1p(np.maximum(-mins, 0))], 1)
    sd = f.std(0)
    keep = sd > 1e-3
    f = (f[:, keep] - f[:, keep].mean(0)) / sd[keep]
    return f / np.sqrt(f.shape[1])


def _sqdist(a, b):
    return np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T, 0)


def facility_location(features, cand, n, used, origin, targets=None) -> list:
    """Eq. (5): greedy facility location over ``cand`` (a (1 - 1/e)-approximation); skips used sources."""
    if n <= 0:
        return []
    targets = cand if targets is None else targets
    d2 = _sqdist(features[targets], features[cand])
    sim = np.exp(-d2 / (np.median(d2) + 1e-9))
    cover = np.zeros(len(targets))
    avail = np.array([origin[c] not in used for c in cand])
    picked = []
    for _ in range(n):
        gain = np.maximum(sim - cover[:, None], 0).sum(0)
        gain[~avail] = -1
        k = int(np.argmax(gain))
        if gain[k] < 0:
            break
        picked.append(cand[k])
        cover = np.maximum(cover, sim[:, k])
        used.add(origin[cand[k]])
        avail &= np.array([origin[c] not in used for c in cand])
    return picked


def k_center(features, cand, n, used, origin) -> list:
    """Farthest-point (k-center) greedy seeded at the medoid; skips used sources."""
    if n <= 0:
        return []
    picked, c = [], features[cand]
    avail = np.array([origin[j] not in used for j in cand])
    dmin = np.full(len(cand), np.inf)
    k = int(np.argmin(((c - c.mean(0)) ** 2).sum(1) + (~avail) * 1e9))
    for _ in range(n):
        picked.append(cand[k])
        used.add(origin[cand[k]])
        avail &= np.array([origin[j] not in used for j in cand])
        dmin = np.minimum(dmin, ((c - c[k]) ** 2).sum(1))
        score = np.where(avail, dmin, -1)
        k = int(np.argmax(score))
        if score[k] < 0:
            break
    return picked


def random_within(ctx: SelectionContext, quotas) -> list:
    """Random frames per scenario; scenarios are filled in descending quota order with distinct sources."""
    quotas = np.asarray(quotas)
    used, out = set(), []
    for s in np.argsort(-quotas, kind="stable"):
        taken = 0
        for j in ctx.rng.permutation(ctx.by_scenario[s]):
            if taken >= quotas[s]:
                break
            if ctx.origin[j] in used:
                continue
            out.append(j)
            used.add(ctx.origin[j])
            taken += 1
    return out


def per_scenario(ctx: SelectionContext, quotas, picker) -> list:
    """Apply ``picker`` (facility_location or k_center) inside each scenario, largest quota first."""
    quotas = np.asarray(quotas)
    used, out = set(), []
    for s in np.argsort(-quotas, kind="stable"):
        out += picker(ctx.features, ctx.by_scenario[s], int(quotas[s]), used, ctx.origin)
    return out


# ------------------------------------------------------------------------------------------ built-in selectors
@register("CR", family="baseline", allocation="clean only", selection="random", needs_signatures=False,
          description="Clean-Random: N random ordinary frames (the default practice).")
def clean_random(ctx, budget, **_):
    return random_within(ctx, [budget] + [0] * (len(ctx.scenarios) - 1))


@register("MR", family="baseline", allocation="pool-proportional", selection="random", needs_signatures=False,
          description="Mixed-Random: N random frames from all clean and degraded renderings.")
def mixed_random(ctx, budget, **_):
    used, out = set(), []
    for j in ctx.rng.permutation(np.nonzero(ctx.in_pool)[0]):
        if len(out) >= budget:
            break
        if ctx.origin[j] not in used:
            out.append(j)
            used.add(ctx.origin[j])
    return out


@register("US", family="baseline", allocation="uniform", selection="random", needs_signatures=False,
          description="Uniform-Scenario: equal quotas for the six scenarios, random frames.")
def uniform_scenario(ctx, budget, **_):
    return random_within(ctx, largest_remainder(np.ones(len(ctx.scenarios)), budget))


@register("HF", family="baseline", allocation="proportional to D_s, no floor", selection="random",
          needs_signatures=False, description="Hard-First: the whole budget on degraded scenarios, quotas "
                                              "proportional to the probe sensitivity, random frames.")
def hard_first(ctx, budget, **_):
    return random_within(ctx, sbc_quotas(ctx.sensitivity, budget, 0.0, 1.0, ctx.scenarios))


@register("AC", family="baseline", allocation="none (global)", selection="facility location",
          needs_signatures=True, description="Activation-Coverage: facility location over the whole pool, "
                                             "no scenario information.")
def activation_coverage(ctx, budget, **_):
    cand = np.nonzero(ctx.in_pool)[0]
    return facility_location(ctx.features, cand, budget, set(), ctx.origin)


@register("SBC", family="reference", allocation="floor + proportional to D_s^gamma",
          selection="facility location", needs_signatures=True,
          description="Scenario-Balanced Calibration: sensitivity-driven quotas with a clean coverage floor, "
                      "representative frames in range-signature space.")
def scenario_balanced(ctx, budget, rho=DEFAULT_RHO, gamma=DEFAULT_GAMMA, **_):
    return per_scenario(ctx, sbc_quotas(ctx.sensitivity, budget, rho, gamma, ctx.scenarios), facility_location)


@register("SBC-U", family="ablation", allocation="uniform", selection="facility location",
          needs_signatures=True, description="SBC selection with uniform quotas.")
def sbc_uniform(ctx, budget, **_):
    return per_scenario(ctx, largest_remainder(np.ones(len(ctx.scenarios)), budget), facility_location)


@register("SA", family="ablation", allocation="floor + proportional to D_s^gamma", selection="random",
          needs_signatures=False, description="SBC quotas with random frames.")
def sbc_quotas_random(ctx, budget, rho=DEFAULT_RHO, gamma=DEFAULT_GAMMA, **_):
    return random_within(ctx, sbc_quotas(ctx.sensitivity, budget, rho, gamma, ctx.scenarios))


@register("SBC-KC", family="ablation", allocation="floor + proportional to D_s^gamma", selection="k-center",
          needs_signatures=True, description="SBC quotas with diversity-seeking k-center selection.")
def sbc_kcenter(ctx, budget, rho=DEFAULT_RHO, gamma=DEFAULT_GAMMA, **_):
    return per_scenario(ctx, sbc_quotas(ctx.sensitivity, budget, rho, gamma, ctx.scenarios), k_center)


@register("SBC-NF", family="ablation", allocation="proportional to D_s^gamma, no floor",
          selection="facility location", needs_signatures=True, description="SBC without the clean floor.")
def sbc_no_floor(ctx, budget, gamma=DEFAULT_GAMMA, **_):
    return per_scenario(ctx, sbc_quotas(ctx.sensitivity, budget, 0.0, gamma, ctx.scenarios), facility_location)


# ------------------------------------------------------------------------------------------ protocol
def validate_selection(ctx: SelectionContext, indices, budget: int) -> list[int]:
    """Enforce the benchmark rules: exactly ``budget`` rows, distinct sources, candidate subset only."""
    idx = [int(j) for j in indices]
    if len(idx) != budget:
        raise ValueError(f"selector returned {len(idx)} rows for a budget of {budget}")
    if any(not 0 <= j < len(ctx.keys) for j in idx):
        raise ValueError("selector returned a row index outside the candidate pool")
    if not all(ctx.in_pool[j] for j in idx):
        raise ValueError("selector returned a frame outside the candidate subset of this seed")
    if len({ctx.origin[j] for j in idx}) != budget:
        raise ValueError("calibration frames must come from distinct source frames")
    return idx


# ------------------------------------------------------------------------------------------ verification
def _fl_trace(features, cand, picks, used, origin, rtol):
    """Every pick maximizes the facility-location gain (within rtol) given the earlier picks."""
    if len(picks) == 0:
        return True
    d2 = _sqdist(features[cand], features[cand])
    sim = np.exp(-d2 / (np.median(d2) + 1e-9))
    position = {int(c): k for k, c in enumerate(cand)}
    cover = np.zeros(len(cand))
    avail = np.array([origin[c] not in used for c in cand])
    for j in picks:
        k = position.get(int(j))
        gain = np.maximum(sim - cover[:, None], 0).sum(0)
        gain[~avail] = -1
        if k is None or not avail[k] or gain[k] < gain.max() - rtol * abs(gain.max()):
            return False
        cover = np.maximum(cover, sim[:, k])
        used.add(origin[cand[k]])
        avail &= np.array([origin[c] not in used for c in cand])
    return True


def _kc_trace(features, cand, picks, used, origin, rtol):
    """Every pick is a farthest point (within rtol); the first one is the medoid-like seed."""
    if len(picks) == 0:
        return True
    c = features[cand]
    position = {int(x): k for k, x in enumerate(cand)}
    avail = np.array([origin[j] not in used for j in cand])
    dmin = np.full(len(cand), np.inf)
    score = -(((c - c.mean(0)) ** 2).sum(1) + (~avail) * 1e9)
    for j in picks:
        k = position.get(int(j))
        if k is None or not avail[k] or score[k] < score.max() - rtol * abs(score.max()):
            return False
        used.add(origin[cand[k]])
        avail &= np.array([origin[x] not in used for x in cand])
        dmin = np.minimum(dmin, ((c - c[k]) ** 2).sum(1))
        score = np.where(avail, dmin, -1)
    return True


_GREEDY_QUOTAS = {
    "SBC": lambda ctx, n, p: sbc_quotas(ctx.sensitivity, n, p.get("rho", DEFAULT_RHO), p.get("gamma", DEFAULT_GAMMA),
                                        ctx.scenarios),
    "SBC-KC": lambda ctx, n, p: sbc_quotas(ctx.sensitivity, n, p.get("rho", DEFAULT_RHO),
                                           p.get("gamma", DEFAULT_GAMMA), ctx.scenarios),
    "SBC-NF": lambda ctx, n, p: sbc_quotas(ctx.sensitivity, n, 0.0, p.get("gamma", DEFAULT_GAMMA), ctx.scenarios),
    "SBC-U": lambda ctx, n, p: largest_remainder(np.ones(len(ctx.scenarios)), n),
}


def verify_selection(ctx: SelectionContext, selector, rows, budget: int, rtol: float = 1e-9, **params) -> str:
    """Check that ``rows`` (indices into ``ctx.keys``, in selection order) is an output of ``selector``.

    Returns ``"identical"`` when re-running the selector reproduces ``rows`` exactly; ``"equivalent"`` when a
    greedy selector (AC or the SBC family) reproduces every step up to exact ties of its greedy criterion
    (relative tolerance ``rtol``), so the verdict does not depend on how a machine breaks floating-point ties;
    ``"different"`` otherwise. Random-family selectors depend only on the seeded generator and must be identical.
    """
    info = resolve_selector(selector)
    rows = [int(j) for j in rows]
    if [int(j) for j in info.fn(ctx, budget, **params)] == rows:
        return "identical"
    if info.name == "AC":
        ok = _fl_trace(ctx.features, np.nonzero(ctx.in_pool)[0], rows, set(), ctx.origin, rtol)
    elif info.name in _GREEDY_QUOTAS:
        quotas = np.asarray(_GREEDY_QUOTAS[info.name](ctx, budget, params))
        trace = _kc_trace if info.name == "SBC-KC" else _fl_trace
        used, start, ok = set(), 0, True
        for s in np.argsort(-quotas, kind="stable"):
            chunk = rows[start:start + int(quotas[s])]
            ok = ok and all(ctx.scenario_index[j] == s for j in chunk) and trace(
                ctx.features, ctx.by_scenario[s], chunk, used, ctx.origin, rtol)
            start += int(quotas[s])
        ok = ok and start == len(rows)
    else:
        ok = False
    return "equivalent" if ok else "different"


def resolve_selector(spec) -> SelectorInfo:
    """A registered name, ``path/to/file.py:function`` or ``package.module:function``."""
    if isinstance(spec, SelectorInfo):
        return spec
    if spec in SELECTORS:
        return SELECTORS[spec]
    if ":" not in spec:
        raise KeyError(f"unknown selector {spec!r}; built-in selectors: {', '.join(SELECTORS)}")
    target, attr = spec.rsplit(":", 1)
    if target.endswith(".py") or Path(target).is_file():
        path = Path(target).resolve()
        name = f"scenecalib_user_{path.stem}"
        module_spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[name] = module
        module_spec.loader.exec_module(module)
    else:
        module = importlib.import_module(target)
    fn = getattr(module, attr)
    for info in SELECTORS.values():
        if info.fn is fn:
            return info
    return SelectorInfo(attr, fn)
