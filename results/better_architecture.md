# Better architecture: memory-gated view attention

## Idea

The cached input is three MobileNetV3-Small descriptors per image (base, flip,
90% crop). All earlier heads collapsed these with a fixed mean before learning.
Two changes were tested:

1. `mlp_viewattn` learns a per-sample weighted sum over the three views.
2. `mlp_memview_proto` replaces the plain view scorer with a small prototype
   memory bank. The mean descriptor queries class-prototype keys; the retrieved
   values bias the three view logits before softmax. The pooled descriptor then
   goes through the same 256-unit hidden layer, dropout 0.5, and logits head.

Prototype keys are built from training labels only, inside each fold.

## 3-fold benchmark (seed 42)

| Variant | Accuracy | Top-5 | Macro F1 | Log loss | ECE | Seconds |
| --- | --- | --- | --- | --- | --- | --- |
| `mlp_highdrop` | 0.4628 | 0.7698 | 0.4565 | 2.0285 | 0.0176 | 15.4 |
| `mlp_viewattn` | 0.4649 | 0.7718 | 0.4581 | 2.0237 | **0.0144** | 21.6 |
| `mlp_memview_slot` | 0.4658 | **0.7740** | 0.4597 | **2.0097** | 0.0196 | 42.8 |
| `mlp_memview_proto` | **0.4676** | 0.7734 | **0.4614** | 2.0102 | 0.0182 | 43.4 |

Memory-gated view attention beats the original plain MLP on accuracy, top-5,
macro F1 and log loss. ECE is slightly worse than the best view-attention plain
head. Prototype keys beat random slot keys on accuracy/F1; slot keys give the
best top-5 and log loss.

## Multi-seed robustness (seeds 7, 13, 42 × 3 folds)

| Variant | Mean accuracy | Std |
| --- | --- | --- |
| `mlp_highdrop` | 0.4640 | 0.0062 |
| `mlp_viewattn` | 0.4665 | 0.0075 |
| `mlp_memview_proto` | **0.4678** | 0.0071 |

Paired by seed and fold:

* vs `mlp_highdrop`: **+0.00381**, **9/9 wins**, approximate 95% CI
  **[+0.00126, +0.00637]**
* vs `mlp_viewattn`: **+0.00137**, **6/9 wins**, approximate 95% CI
  **[+0.00009, +0.00264]**

This is a cleaner result than the earlier hidden-layer memory variants, whose
confidence intervals crossed zero. The trade-off remains overfitting: the
memory-gated model's mean train-validation gap is 0.1412 vs 0.1254 for the
plain MLP (+0.0157).

## Negative result

Adding a second AstroMod memory layer to the classifier hidden stack on top of
memory-gated view attention (`astro_memview_proto`) was both slower
(~275s/fold) and worse (0.4630 accuracy). The useful memory location is the
view mixer, not the hidden classifier layer.

## Conclusion

The better architecture is **prototype-memory-gated view attention**. It is the
first variant with a paired multi-seed confidence interval that excludes zero
against the strongest original plain MLP. It is not perfectly calibrated and
still fits training harder, so the honest claim is a statistically supported
head-only gain, not a general solution.
