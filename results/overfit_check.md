# Overfitting / robustness check

Diagnostic only: this does not rewrite the headline benchmark outputs.

Setup: `mlp_highdrop` vs `astro_proto_wide_wd`, seeds `7,13,42`, the same
three stratified folds, same 12-epoch budget, batch 512, AdamW lr 0.001,
early-stopping patience 3. Each variant has 9 evaluations (3 seeds × 3 folds).

## Aggregates over 9 evaluations

| Variant | Best val accuracy | Train accuracy at best epoch | Train−val accuracy gap | Best val loss | Best epoch |
| --- | --- | --- | --- | --- | --- |
| `mlp_highdrop` | 0.4640 ± 0.0058 | 0.5895 | 0.1254 ± 0.0123 | 2.0296 | 11.8 |
| `astro_proto_wide_wd` | **0.4657 ± 0.0055** | 0.5987 | 0.1330 ± 0.0117 | **2.0260** | 11.7 |

## Paired comparison

`astro_proto_wide_wd - mlp_highdrop`, matched by seed and fold:

* mean accuracy gain: **+0.00169**
* std of paired gains: 0.00264
* wins: **7 / 9**
* approximate 95% CI: **[-0.00034, +0.00372]**
* paired train−val gap change: **+0.00759** (memory fits the training split harder)

Per-run accuracy deltas: `+0.0018, +0.0053, +0.0042, -0.0034, +0.0007,
+0.0013, +0.0022, -0.0005, +0.0037`.

## Follow-up variants (same 9 seed-fold evaluations each)

| Variant | Best val accuracy | Train−val gap | Best val loss | Wins vs `mlp_highdrop` | Approx. 95% CI of gain |
| --- | --- | --- | --- | --- | --- |
| `astro_proto_wide_wd` | 0.4657 ± 0.0055 | 0.1330 ± 0.0117 | 2.0260 | 7 / 9 | [-0.00034, +0.00372] |
| `astro_proto_dom8` | 0.4657 ± 0.0058 | 0.1321 | 2.0251 | 5 / 9 | [-0.00076, +0.00405] |
| `astro_proto_regheavy` | 0.4653 ± 0.0057 | 0.1333 | 2.0244 | 6 / 9 | [-0.00082, +0.00335] |

Grouped gates (`dom8`) and heavier memory regularization did **not** reduce the
train-validation gap enough to make the result decisive. `wide_wd` remains the
most consistent variant, but all three confidence intervals cross zero.

## Memory-gated view attention (best architecture)

Seeds 7, 13, 42 × 3 folds:

| Variant | Mean accuracy | Std | Train−val gap |
| --- | --- | --- | --- |
| `mlp_highdrop` | 0.4640 | 0.0062 | 0.1254 |
| `mlp_viewattn` | 0.4665 | 0.0075 | — |
| `mlp_memview_proto` | **0.4678** | 0.0071 | 0.1412 |

Paired results:

* vs `mlp_highdrop`: +0.00381, **9/9 wins**, CI **[+0.00126, +0.00637]**
* vs `mlp_viewattn`: +0.00137, 6/9 wins, CI [+0.00009, +0.00264]

Unlike the hidden-layer designs, the view-mixer memory has a confidence
interval that excludes zero against the original plain MLP. It still has a
larger train-validation gap (+0.0157), so the gain is not free calibration.

## Interpretation

Hidden-layer AstroMod variants were modest and not decisive. Moving memory into
the view mixer produced the first statistically supported head-only gain, with
all 9 seed-fold wins against `mlp_highdrop`. This is a better architecture, not
evidence that any memory placement helps: adding a hidden-layer AstroMod on top
made results worse and much slower. Every run used the full 12 epochs; early
stopping did not fire.

Raw per-run values: `results/dogs_overfit_check.csv`,
`results/dogs_overfit_check_dom8.csv`, `results/dogs_overfit_check_regheavy.csv`,
`results/dogs_overfit_check_memview42.csv`.
Per-epoch curves: `results/dogs_overfit_history*.csv`.
Configs: `results/dogs_overfit_manifest*.json`.
