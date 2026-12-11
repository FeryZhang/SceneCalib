# Adding a calibration-set selector

SceneCalib compares **selectors**: functions that decide which *N* candidate frames calibrate the INT8 model. Data, conversion toolchain and metrics are fixed by the [protocol](PROTOCOL.md), so a new method is a single Python function.

## 1. The interface

```python
def my_selector(ctx: SelectionContext, budget: int, **params) -> list[int]:
    """Return `budget` row indices into ctx.keys."""
```

| `ctx` field | Meaning |
|:--|:--|
| `ctx.keys` | the 2,400 candidate rows `(voc_image_id, scenario)` |
| `ctx.origin[j]` | source frame of row `j` |
| `ctx.scenarios` | the six calibration scenarios `("clean", "lowlight@3", "fog@3", "motion@3", "noise@3", "contrast@3")` |
| `ctx.scenario_index[j]` | position of the scenario of row `j` in `ctx.scenarios` |
| `ctx.by_scenario[s]` | rows of scenario `s` inside this seed's candidate subset |
| `ctx.in_pool` | boolean mask of the candidate subset (75 % of the pool source frames) |
| `ctx.rng` | the seeded `numpy.random.Generator`; use it for all randomness |
| `ctx.features` | standardized range signatures aligned with `ctx.keys` (when `needs_signatures=True`) |
| `ctx.sensitivity` | probe disagreement D<sub>s</sub> per scenario |

Building blocks in `scenecalib.selectors`: `random_within`, `per_scenario`, `largest_remainder`, `sbc_quotas`, `facility_location`, `k_center`.

## 2. Example

```python
# my_selectors.py
from scenecalib import register
from scenecalib.selectors import facility_location, per_scenario, sbc_quotas


@register("SBC-Sqrt", description="SBC quotas with square-root emphasis and a smaller clean floor")
def sbc_sqrt(ctx, budget, rho=0.25, gamma=0.5, **_):
    quotas = sbc_quotas(ctx.sensitivity, budget, rho=rho, gamma=gamma, scenarios=ctx.scenarios)
    return per_scenario(ctx, quotas, facility_location)
```

Pass `needs_signatures=False` to `register` when the selector does not read `ctx.features`; the benchmark then skips the signature pass.

## 3. Run and report

```bash
# YOLOX-Tiny: seeds 0 and 1; YOLOv8n: seeds 0, 1 and 2 (protocol, section 5); records go to runs/
scenecalib run --model yolox_tiny --selector my_selectors.py:sbc_sqrt --budget 64 --seeds 0 1
scenecalib run --model yolov8n    --selector my_selectors.py:sbc_sqrt --budget 64 --seeds 0 1 2

# compare against the released baselines on matched seeds
scenecalib report --results results/runs.jsonl runs --out runs/RESULTS.md
```

Selector parameters are passed with `--param key=value` (repeatable); records of non-default parameters get a short hash suffix, or a name of your choice with `--tag`.

## 4. Rules, enforced automatically

1. Exactly `budget` rows.
2. `budget` distinct source frames.
3. Only rows of the seed's candidate subset (`ctx.in_pool`).
4. No test-split data of any kind; the context does not expose it.
5. Deterministic given `ctx.rng`.

## 5. Submitting to the leaderboard

Open a pull request with:

- [ ] the selector source under `contrib/<method>.py`;
- [ ] run records for *N* = 64 on seeds {0, 1, 2} (YOLOv8n) and {0, 1} (YOLOX-Tiny), appended to `results/runs.jsonl` (each record in `runs/` is a single line);
- [ ] `scenecalib replay --id <your run ids>` reporting `identical` or `equivalent`;
- [ ] the regenerated `docs/RESULTS.md` and README leaderboard (`scenecalib report --readme README.md --figures assets`).
