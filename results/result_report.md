# Stanford Dogs benchmark report

Backbone: **MobileNetV3-Small** at 128 px, three views (base, flip, 90% crop).
Split: stratified 3-fold CV over the cached 80% subset (16464 images).
Budget: 12 epochs, batch 512, AdamW lr 0.001, early stopping patience 3.

## Headline results (mean ± std over folds)

| Variant | Accuracy | Top-5 | Macro F1 | Log loss | ECE | Trainable | Mem params | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| linear | 0.4559 ± 0.0053 | 0.7553 ± 0.0051 | 0.4504 ± 0.0065 | 2.1468 ± 0.0072 | 0.0399 ± 0.0075 | 138,360 | 0 | 6.3 |
| mlp | 0.4579 ± 0.0079 | 0.7615 ± 0.0053 | 0.4515 ± 0.0083 | 2.1070 ± 0.0277 | 0.0785 ± 0.0126 | 326,008 | 0 | 16.0 |
| mlp_highdrop | 0.4628 ± 0.0066 | 0.7698 ± 0.0029 | 0.4565 ± 0.0065 | 2.0285 ± 0.0077 | 0.0176 ± 0.0019 | 326,008 | 0 | 14.6 |
| mlp_mixup | 0.4568 ± 0.0075 | 0.7575 ± 0.0026 | 0.4501 ± 0.0070 | 2.1449 ± 0.0318 | 0.0917 ± 0.0121 | 326,008 | 0 | 16.2 |
| mlp_highwd | 0.4566 ± 0.0078 | 0.7608 ± 0.0041 | 0.4507 ± 0.0083 | 2.1077 ± 0.0268 | 0.0782 ± 0.0143 | 326,008 | 0 | 12.4 |
| mlp_noise | 0.4573 ± 0.0071 | 0.7617 ± 0.0047 | 0.4509 ± 0.0071 | 2.1033 ± 0.0270 | 0.0732 ± 0.0127 | 326,008 | 0 | 10.7 |
| mlp_all | 0.4596 ± 0.0054 | 0.7635 ± 0.0029 | 0.4516 ± 0.0048 | 2.0479 ± 0.0158 | 0.0249 ± 0.0077 | 326,008 | 0 | 10.3 |
| astro_slot_drop | 0.4630 ± 0.0071 | 0.7677 ± 0.0048 | 0.4561 ± 0.0081 | 2.0297 ± 0.0161 | 0.0174 ± 0.0033 | 349,896 | 24,144 | 16.6 |
| astro_slot_wide | 0.4632 ± 0.0057 | 0.7688 ± 0.0005 | 0.4576 ± 0.0058 | 2.0268 ± 0.0082 | 0.0192 ± 0.0004 | 389,784 | 64,032 | 27.5 |
| astro_proto_wide | 0.4644 ± 0.0056 | 0.7709 ± 0.0027 | 0.4578 ± 0.0058 | 2.0237 ± 0.0097 | 0.0175 ± 0.0059 | 389,784 | 64,032 | 40.4 |
| astro_proto_wide_noreg | 0.4639 ± 0.0071 | 0.7687 ± 0.0043 | 0.4570 ± 0.0075 | 2.0272 ± 0.0158 | 0.0146 ± 0.0019 | 389,784 | 64,032 | 23.0 |
| astro_proto_wide_wd | 0.4646 ± 0.0058 | 0.7705 ± 0.0035 | 0.4577 ± 0.0066 | 2.0277 ± 0.0156 | 0.0149 ± 0.0023 | 389,784 | 64,032 | 21.4 |
| astro_proto_xl | 0.4653 ± 0.0064 | 0.7696 ± 0.0043 | 0.4585 ± 0.0069 | 2.0275 ± 0.0193 | 0.0183 ± 0.0011 | 454,840 | 129,088 | 26.8 |
| astro_proto_xl_wd | 0.4649 ± 0.0064 | 0.7701 ± 0.0030 | 0.4580 ± 0.0071 | 2.0276 ± 0.0186 | 0.0178 ± 0.0012 | 454,840 | 129,088 | 20.9 |
| astro_proto_xl_noreg | 0.4656 ± 0.0066 | 0.7716 ± 0.0027 | 0.4589 ± 0.0064 | 2.0198 ± 0.0089 | 0.0211 ± 0.0051 | 454,840 | 129,088 | 18.3 |
| astro_proto_dom4 | 0.4632 ± 0.0064 | 0.7683 ± 0.0043 | 0.4567 ± 0.0071 | 2.0320 ± 0.0213 | 0.0157 ± 0.0005 | 372,888 | 47,136 | 28.6 |
| astro_proto_dom8 | 0.4639 ± 0.0057 | 0.7699 ± 0.0017 | 0.4575 ± 0.0053 | 2.0208 ± 0.0152 | 0.0145 ± 0.0066 | 370,072 | 44,320 | 18.4 |
| astro_proto_bonly | 0.4633 ± 0.0060 | 0.7715 ± 0.0025 | 0.4568 ± 0.0060 | 2.0234 ± 0.0105 | 0.0170 ± 0.0056 | 371,352 | 45,600 | 14.6 |
| astro_proto_regheavy | 0.4646 ± 0.0066 | 0.7714 ± 0.0020 | 0.4580 ± 0.0069 | 2.0230 ± 0.0101 | 0.0179 ± 0.0047 | 389,784 | 64,032 | 31.8 |
| astro_proto_smooth | 0.4621 ± 0.0064 | 0.7642 ± 0.0034 | 0.4555 ± 0.0059 | 2.0647 ± 0.0147 | 0.0545 ± 0.0092 | 389,784 | 64,032 | 26.0 |
| astro_gate_wide | 0.4620 ± 0.0048 | 0.7639 ± 0.0034 | 0.4537 ± 0.0056 | 2.0905 ± 0.0163 | 0.0638 ± 0.0115 | 417,560 | 91,808 | 50.5 |
| astro_ema_wide | 0.4626 ± 0.0056 | 0.7667 ± 0.0042 | 0.4557 ± 0.0064 | 2.0308 ± 0.0199 | 0.0178 ± 0.0024 | 375,960 | 50,208 | 46.1 |
| astro_cross_fast | 0.4624 ± 0.0068 | 0.7672 ± 0.0049 | 0.4544 ± 0.0078 | 2.0392 ± 0.0201 | 0.0243 ± 0.0081 | 454,456 | 128,704 | 69.3 |
| astro_cross_dom8 | 0.4618 ± 0.0074 | 0.7664 ± 0.0022 | 0.4545 ± 0.0087 | 2.0420 ± 0.0217 | 0.0260 ± 0.0049 | 413,800 | 88,048 | 69.4 |
| mlp_viewattn | 0.4649 ± 0.0078 | 0.7718 ± 0.0042 | 0.4581 ± 0.0088 | 2.0237 ± 0.0226 | 0.0144 ± 0.0017 | 362,937 | 0 | 21.6 |
| astro_proto_viewattn | 0.4636 ± 0.0046 | 0.7692 ± 0.0035 | 0.4572 ± 0.0050 | 2.0211 ± 0.0142 | 0.0163 ± 0.0044 | 389,784 | 64,032 | 44.7 |
| astro_proto_viewattn_dom8 | 0.4639 ± 0.0039 | 0.7671 ± 0.0016 | 0.4571 ± 0.0041 | 2.0364 ± 0.0064 | 0.0209 ± 0.0042 | 370,072 | 44,320 | 38.9 |
| astro_slot_viewattn_both | 0.4636 ± 0.0059 | 0.7697 ± 0.0050 | 0.4569 ± 0.0070 | 2.0235 ± 0.0152 | 0.0188 ± 0.0034 | 406,936 | 81,184 | 60.6 |
| astro_slot_viewattn_prev | 0.4629 ± 0.0064 | 0.7711 ± 0.0045 | 0.4561 ± 0.0071 | 2.0268 ± 0.0178 | 0.0188 ± 0.0068 | 370,072 | 44,320 | 46.0 |
| astro_gate_viewattn_both | 0.4593 ± 0.0062 | 0.7620 ± 0.0068 | 0.4524 ± 0.0073 | 2.1285 ± 0.0258 | 0.0861 ± 0.0022 | 413,768 | 88,016 | 62.4 |
| mlp_memview_slot | 0.4658 ± 0.0078 | 0.7740 ± 0.0020 | 0.4597 ± 0.0085 | 2.0097 ± 0.0146 | 0.0196 ± 0.0054 | 381,537 | 18,600 | 42.8 |
| mlp_memview_proto | 0.4676 ± 0.0083 | 0.7734 ± 0.0015 | 0.4614 ± 0.0092 | 2.0102 ± 0.0143 | 0.0182 ± 0.0050 | 381,537 | 18,600 | 27.7 |
| mlp_memview_proto_scaled | 0.4672 ± 0.0082 | 0.7748 ± 0.0011 | 0.4605 ± 0.0090 | 2.0077 ± 0.0144 | 0.0167 ± 0.0052 | 381,538 | 18,600 | 29.0 |
| mlp_memview_proto_mdrop | 0.4678 ± 0.0066 | 0.7717 ± 0.0022 | 0.4622 ± 0.0078 | 2.0105 ± 0.0165 | 0.0173 ± 0.0026 | 381,537 | 18,600 | 27.2 |
| mlp_memview_proto_scaled_mdrop | 0.4688 ± 0.0047 | 0.7722 ± 0.0023 | 0.4629 ± 0.0056 | 2.0131 ± 0.0135 | 0.0221 ± 0.0018 | 381,538 | 18,600 | 27.7 |
| astro_memview_proto | 0.4630 ± 0.0051 | 0.7700 ± 0.0045 | 0.4564 ± 0.0057 | 2.0273 ± 0.0151 | 0.0176 ± 0.0049 | 370,072 | 44,320 | 274.8 |

## Conclusion

Recommended architecture: **mlp_memview_proto_scaled_mdrop**. Instead of gating a hidden layer, it places prototype memory inside the view-pooling step: a memory bank biases the softmax weights over the three MobileNet views before the classifier. The class prototypes are computed from training views only, so no validation labels are used. This variant adds a learned memory-bias scale and light memory dropout to stabilize the view-memory signal.
It beats **mlp_highdrop** on 4/5 metrics: accuracy +0.0060; top-5 +0.0024; macro-F1 +0.0064; log loss -0.0154. It is worse on ECE +0.0045.
Caution: this recommendation is based on the 3-fold cached benchmark. Run a multi-seed check before making a strong claim. The previous `mlp_memview_proto` had a positive multi-seed CI against `mlp_highdrop`; this regularized variant should be validated the same way.
Learned view-attention alone is already a better plain architecture: accuracy 0.4649, top-5 0.7718, log loss 2.0237, ECE 0.0144. Memory-gated view attention improves accuracy/F1/log loss on top of it, but ECE is slightly worse. See `results/better_architecture.md`.
Adding a second hidden-layer AstroMod on top of memory-gated view attention was much slower and worse, so the useful memory location is the view mixer, not the classifier hidden layer.
Cross-memory was made efficient by projecting each view once and reusing hidden tokens for keys and values: memory params fell from ~1.66M to 128,704. It still trails the plain head on accuracy, so multi-view cross-attention is a negative result here rather than a win.

## Top memory mechanisms

By hidden-layer accuracy: **astro_proto_xl_noreg**, **astro_proto_xl**, **astro_proto_xl_wd**

The strongest overall mechanism is prototype memory used at the view mixer: keys are initialized from class prototypes and the retrieved values bias which MobileNet view contributes per sample. Hidden-layer prototype memory remains the best AstroMod-only design but is now second to the view-mixer architecture.

## Reproducibility

Seed: 42. Cache SHA-256: `47d2467090cd19fa302c487d9ed77f97f330f62299bbd1cfd58faa2ba364a12e`.
Labels SHA-256: `fe03fba6e540a43e186ef456ea8ba65ad881902b48850bff8fe7ea7db5e80a91`.
Python 3.14.2, Keras 3.15.1, NumPy 2.5.4.

Full per-fold metrics are in `results/dogs_benchmark.csv`; means and standard deviations are in `results/dogs_benchmark_summary.csv`; fold indices and exact variant configs are in `results/reproducibility_manifest.json`.
