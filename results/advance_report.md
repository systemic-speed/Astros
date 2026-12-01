# Advance report: memory-vs-MLP follow-up

This report records the extra experiments run after the first memory-vs-plain
result. All runs use the same MobileNetV3-Small 3-view cache, the same three
stratified folds, dropout 0.5, 12 epochs, batch 512, and AdamW lr 1e-3.

It is historical: the later memory-gated view-attention architecture in
`results/better_architecture.md` supersedes the hidden-layer choices below.

## 1. Robustness check of the first winner

`astro_proto_wide_wd` vs `mlp_highdrop`, 3 seeds × 3 folds:

| Variant | Best val accuracy | Train−val gap | Val loss | Wins |
| --- | --- | --- | --- | --- |
| `mlp_highdrop` | 0.4640 ± 0.0058 | 0.1254 | 2.0296 | -- |
| `astro_proto_wide_wd` | 0.4657 ± 0.0055 | 0.1330 | 2.0260 | 7 / 9 |

Paired gain: +0.0017 accuracy, approximate 95% CI
[-0.00034, +0.00372]. The memory head fits training harder and the gain is not
statistically decisive.

## 2. Lower-capacity gate sweep

| Variant | Accuracy | Top-5 | Macro F1 | Log loss | ECE | Mem params | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `astro_proto_wide_wd` | 0.4646 | 0.7705 | 0.4577 | 2.0277 | 0.0149 | 64,032 | 31.1 |
| `astro_proto_dom4` | 0.4632 | 0.7683 | 0.4567 | 2.0320 | 0.0157 | 47,136 | 28.6 |
| `astro_proto_dom8` | 0.4639 | 0.7699 | 0.4575 | **2.0208** | **0.0145** | 44,320 | **18.4** |
| `astro_proto_bonly` | 0.4633 | **0.7715** | 0.4568 | 2.0234 | 0.0170 | 45,600 | 14.6 |
| `astro_proto_regheavy` | **0.4646** | 0.7714 | **0.4580** | 2.0230 | 0.0179 | 64,032 | 31.8 |
| `astro_proto_smooth` | 0.4621 | 0.7642 | 0.4555 | 2.0647 | 0.0545 | 64,032 | 26.0 |

Findings:

* Grouped gates (`domain=8`) halve memory parameters, improve log loss/ECE, and
  cut runtime to 18.4s/fold, but do not improve headline accuracy.
* Output-only gates are fast and top-5 competitive, but not more accurate.
* Heavier memory regularization matches the best accuracy and top-5, but hurts
  calibration.
* Label smoothing clearly hurts this head-only setup.

Multi-seed follow-up: `dom8` wins 5/9 seed-folds (CI [-0.00076, +0.00405]);
`regheavy` wins 6/9 (CI [-0.00082, +0.00335]). Neither is more robust than
`wide_wd`.

## 3. Efficient cross-memory rewrite

The old cross-memory built its value matrix directly from flattened tokens,
costing about 1.66M memory parameters. `MemoryRouter` now projects each token
once into the router hidden space and reuses that hidden representation for both
keys and values.

| Variant | Accuracy | Mem params | Seconds |
| --- | --- | --- | --- |
| old `astro_cross` (earlier run) | 0.4327 | 1,660,320 | 115.6 |
| `astro_cross_fast` | 0.4624 | 128,704 | 69.3 |
| `astro_cross_dom8` | 0.4618 | 88,048 | 69.4 |

The rewrite cuts memory parameters by ~13× and improves accuracy substantially
relative to the old cross implementation, but it still trails both
`mlp_highdrop` (0.4628) and `astro_proto_wide_wd` (0.4646), and remains slow.
Cross-view attention is therefore an efficient but negative result here.

## Current recommendation

* Accuracy/all-metric choice: `astro_proto_wide_wd`.
* Efficiency/calibration choice: `astro_proto_dom8`.
* Do not claim a decisive win: multi-seed intervals cross zero and memory
  variants have a larger train-validation gap.

Next meaningful step would be a stronger backbone or end-to-end fine-tuning,
not further head-only hyperparameter search.
