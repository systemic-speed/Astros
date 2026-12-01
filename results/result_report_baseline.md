# Stanford Dogs benchmark report

Backbone: **MobileNetV3-Small** at 128 px, three views (base, flip, 90% crop).
Split: stratified 3-fold CV over the cached 80% subset (16464 images).
Budget: 12 epochs, batch 512, AdamW lr 0.001, early stopping patience 3.

## Headline results (mean ± std over folds)

| Variant | Accuracy | Top-5 | Macro F1 | Log loss | ECE | Trainable | Mem params | Seconds |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| linear | 0.4559 ± 0.0053 | 0.7553 ± 0.0051 | 0.4504 ± 0.0065 | 2.1468 ± 0.0072 | 0.0399 ± 0.0075 | 138,360 | 0 | 6.3 |
| mlp | 0.4579 ± 0.0079 | 0.7615 ± 0.0053 | 0.4515 ± 0.0083 | 2.1070 ± 0.0277 | 0.0785 ± 0.0126 | 326,008 | 0 | 16.0 |
| mlp_highdrop | 0.4628 ± 0.0066 | 0.7698 ± 0.0029 | 0.4565 ± 0.0065 | 2.0285 ± 0.0077 | 0.0176 ± 0.0019 | 326,008 | 0 | 12.2 |
| mlp_mixup | 0.4568 ± 0.0075 | 0.7575 ± 0.0026 | 0.4501 ± 0.0070 | 2.1449 ± 0.0318 | 0.0917 ± 0.0121 | 326,008 | 0 | 16.2 |
| mlp_highwd | 0.4566 ± 0.0078 | 0.7608 ± 0.0041 | 0.4507 ± 0.0083 | 2.1077 ± 0.0268 | 0.0782 ± 0.0143 | 326,008 | 0 | 12.4 |
| mlp_noise | 0.4573 ± 0.0071 | 0.7617 ± 0.0047 | 0.4509 ± 0.0071 | 2.1033 ± 0.0270 | 0.0732 ± 0.0127 | 326,008 | 0 | 10.7 |
| mlp_all | 0.4596 ± 0.0054 | 0.7635 ± 0.0029 | 0.4516 ± 0.0048 | 2.0479 ± 0.0158 | 0.0249 ± 0.0077 | 326,008 | 0 | 10.3 |
| astro_gate | 0.4258 ± 0.0090 | 0.7348 ± 0.0080 | 0.4208 ± 0.0099 | 2.6247 ± 0.1926 | 0.2037 ± 0.0561 | 368,136 | 42,384 | 10.9 |
| astro_slot | 0.4477 ± 0.0045 | 0.7523 ± 0.0071 | 0.4420 ± 0.0044 | 2.2229 ± 0.0247 | 0.1137 ± 0.0103 | 349,896 | 24,144 | 14.6 |
| astro_prototype | 0.4476 ± 0.0041 | 0.7529 ± 0.0069 | 0.4423 ± 0.0042 | 2.2217 ± 0.0370 | 0.1153 ± 0.0122 | 349,896 | 24,144 | 14.4 |
| astro_ema | 0.4475 ± 0.0049 | 0.7522 ± 0.0069 | 0.4417 ± 0.0042 | 2.2230 ± 0.0294 | 0.1132 ± 0.0139 | 349,832 | 24,080 | 13.9 |
| astro_cross | 0.4327 ± 0.0034 | 0.7351 ± 0.0070 | 0.4276 ± 0.0035 | 2.5458 ± 0.0240 | 0.1978 ± 0.0046 | 1,986,072 | 1,660,320 | 115.6 |
| astro_slot_orth | 0.4479 ± 0.0043 | 0.7517 ± 0.0066 | 0.4427 ± 0.0043 | 2.2253 ± 0.0331 | 0.1173 ± 0.0102 | 349,896 | 24,144 | 38.4 |
| astro_slot_contrast | 0.4475 ± 0.0042 | 0.7518 ± 0.0064 | 0.4423 ± 0.0041 | 2.2236 ± 0.0321 | 0.1169 ± 0.0103 | 349,896 | 24,144 | 27.3 |
| astro_slot_all | 0.4420 ± 0.0056 | 0.7476 ± 0.0058 | 0.4363 ± 0.0062 | 2.2763 ± 0.0293 | 0.1353 ± 0.0125 | 349,896 | 24,144 | 34.2 |

## Top memory mechanisms

**astro_slot**, **astro_prototype**

The plain MLP head and the AstroMod-gated head use the same hidden width, dropout, optimizer, and fold indices. The `astro_slot_all` row adds the full regularization/augmentation stack to the best single memory design.

## Reproducibility

Seed: 42. Cache SHA-256: `47d2467090cd19fa302c487d9ed77f97f330f62299bbd1cfd58faa2ba364a12e`.
Labels SHA-256: `fe03fba6e540a43e186ef456ea8ba65ad881902b48850bff8fe7ea7db5e80a91`.
Python 3.14.2, Keras 3.15.1, NumPy 2.5.4.

Full per-fold metrics are in `results/dogs_benchmark.csv`; means and standard deviations are in `results/dogs_benchmark_summary.csv`; fold indices and exact variant configs are in `results/reproducibility_manifest.json`.
