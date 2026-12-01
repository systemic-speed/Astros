# CYTOS / Astros

Context-gated, collapseable parameter-efficient adaptation for Keras.

`AstroMod` wraps a frozen `Dense`/`Conv` layer with gates computed from a small
context vector. Gates start at identity, so an untrained adapter is an exact
copy of the base model. `collapse()` folds trained gates back into ordinary
Keras layers.

Version 0.2 is a clean API break: the old `memory=0`, `experts=`, and
`src.astrocyte` imports are gone. Use `cytos` and `MemorySpec`.

## Install

```bash
pip install -e .            # core package
pip install -e '.[data,torch]'  # Stanford Dogs cache builders and benchmark
```

## Quick start

```python
import keras as k
from cytos import quick_adapt, quick_collapse

base = k.Model(...)  # Functional or built Sequential model

# Adapt the last weighted layer with a slot-memory router.
model = quick_adapt(base, outputs=120, memory="slot")
model.fit(x_train, y_train, validation_split=0.2)

# Fold the learned gates into plain layers for deployment.
plain = quick_collapse(model, base, x_calibration[:8], fold="exact")
```

Need more control? Use the explicit API:

```python
from cytos import AdaptSpec, MemorySpec, adapt

spec = AdaptSpec(
    outputs=120,
    target="features",              # name, index, or list
    ctx="input",
    memory=MemorySpec(kind="prototype", slots=8, hidden=16,
                      prototypes=train_class_prototypes),
)
model = adapt(base, spec)
```

`fold="exact"` uses one calibration row and is exact for that example.
`fold="average"` averages gates over a calibration set. Post-activation output
gates are preserved as fixed `ConstScale` layers.

## Memory choices

```python
from cytos import list_memory_kinds
print(list_memory_kinds())  # ('gate', 'slot', 'prototype', 'ema', 'cross')
```

| Kind | Meaning |
| --- | --- |
| `gate` | Plain MLP gate, no memory bank. |
| `slot` | Softmax attention over learned random keys. |
| `prototype` | Keys initialized from supplied data prototypes (`prototypes=` is required). |
| `ema` | Keys are a running EMA of context embeddings. |
| `cross` | Query attends over an explicit `(tokens, features)` tensor. |

Example overrides:

```python
model = quick_adapt(
    base,
    outputs=120,
    memory="prototype",
    memory_options={"prototypes": prototypes, "slots": 8},
    ctx="input",
)
```

For `cross`, pass `memory_options={"context_shape": (n_views, dim)}`. Tokens
are projected once and reused for both keys and values, so memory cost scales
with `hidden`, not raw token width.

Memory regularizers: `none`, `orth`, `orth_entropy`, `contrast`.

Prototypes must match the width of the query context. With `ctx="input"` that is
the pooled feature width; with the default `ctx="both"` it is twice that, so
`ctx="input"` is the simpler choice for `prototype` memory.

Context modes: `input`, `prev`, `both`, `grid`, `all`. The old `external` mode
was removed because it could not be used.

## Calibration check

```python
from cytos import classification_metrics, fit_temperature, temperature_scaled_metrics

temp = fit_temperature(logits_cal, y_cal)  # calibration split only
metrics = classification_metrics(y_test, logits_test, n_classes=120)
calibration = temperature_scaled_metrics(y_test, logits_test, temp)
print(metrics["ece"], calibration["ece_scaled"])
```

Fit the temperature on a split that is not used for scoring. Fitting and scoring
on the same split gives optimistic calibration numbers.

With several memory adapters, `routing(model, x, index=i)` selects which router
to read; `index=0` is the first memory router in model order.

## Stanford Dogs benchmark

The cached 80% subset is used unchanged. Cache shape is `(16464, 3, 1152)`:
three MobileNetV3-Small views per image at 128 px (base, flip, 90% center crop),
each avg+max pooled.

```bash
# Build the cache once (resumes automatically if interrupted).
python experiments/build_mobilenet_cache.py

# Show available named sets.
python experiments/run_dogs_benchmark.py --list-variants

# Fast smoke test: 3 variants.
python experiments/run_dogs_benchmark.py --set quick --folds 1

# Recommended comparison set, full 3 folds.
python experiments/run_dogs_benchmark.py --set best

# Rebuild report/CSV/manifest from completed folds (no training).
python experiments/run_dogs_benchmark.py --finalize-only

# Multi-seed robustness diagnostic.
python experiments/check_overfit.py --set best --tag best
```

All runs are checkpointed in `results/dogs_benchmark.partial.csv`. Use
`--variants name1,name2` to override a set, or `--finalize-only` to assemble
the final tables without retraining.

The benchmark reports accuracy, top-5, macro F1, log loss, ECE, parameter
counts, and runtime. The headline result is `mlp_memview_proto_scaled_mdrop`
(0.4688 accuracy, 3-fold): prototype memory biases the three view logits before
classification, with a learned memory-bias scale and light memory dropout.
Caution: this newest variant has 3-fold evidence only. The validated baseline
`mlp_memview_proto` has 9/9 wins over `mlp_highdrop` across seeds 7/13/42
(paired gain +0.00381, approx. 95% CI [+0.00126, +0.00637]).

Reports:

* `results/result_report.md` - headline benchmark table
* `results/better_architecture.md` - memory-gated view attention result
* `results/overfit_check.md` - multi-seed robustness/train-val gap
* `results/reproducibility_manifest.json` - seeds, folds, hashes, configs

The legacy VGG cache (`dogs_vgg_cache/`) is preserved but no longer used by the
headline benchmark.

## Tests

```bash
python -m pytest -q
```

Tests cover config round trips, all memory kinds, identity starts, exact
collapse, scale-layer preservation, metric sanity, and the convenience API.

## Design constraints

* Research novelty prioritized over squeezing out a few accuracy points.
* No paper claims; memory gating is an engineering mechanism under test.
* CPU-only runs are bounded; every reported number has a runtime attached.
* Heavy dependencies (`torch`, `torchvision`, `kagglehub`) are optional extras.
