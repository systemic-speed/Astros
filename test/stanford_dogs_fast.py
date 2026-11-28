"""Efficient Stanford Dogs run using the rebuilt VGG block4 feature cache.

The original train_128.npy has mismatched labels after ~1400 rows, so this
script uses train_128_fixed.npy plus the labels saved alongside it.  Features
are pooled once into a small float32 array and standardized, so training only
fits a shallow classifier head on CPU.
"""

import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import time
from pathlib import Path

import keras as k
import numpy as np

try:
    import torch
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
except ImportError:
    pass

SEED = 42
CACHE = Path("./dogs_vgg_cache/train_128_fixed.npy")
LABELS_FILE = Path("./dogs_vgg_cache/train_labels.npy")
BATCH_SIZE = 512
EPOCHS = 20


def pool_features(features: np.ndarray) -> np.ndarray:
    """Collapse 8x8x512 maps into avg+max descriptors in manageable chunks."""
    pooled = np.empty((features.shape[0], 1024), dtype="float32")
    for start in range(0, features.shape[0], 1024):
        end = min(start + 1024, features.shape[0])
        block = np.asarray(features[start:end], dtype="float32")
        pooled[start:end, :512] = block.mean(axis=(1, 2))
        pooled[start:end, 512:] = block.max(axis=(1, 2))
    return pooled


def main() -> None:
    start_time = time.perf_counter()
    if not CACHE.exists() or not LABELS_FILE.exists():
        raise FileNotFoundError(
            f"missing {CACHE} or {LABELS_FILE}; run test/build_dogs_cache.py first")

    labels = np.load(LABELS_FILE)
    features = np.load(CACHE, mmap_mode="r")
    if features.shape[0] != len(labels):
        raise ValueError("feature cache and labels have different lengths")
    if not np.any(features != 0, axis=(1, 2, 3)).all():
        raise ValueError("feature cache contains unwritten rows; resume the build")

    print(f"pooling {features.shape[0]} feature maps", flush=True)
    pooled = pool_features(features)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(labels))
    n_val = int(0.1 * len(labels))
    val_ids, train_ids = order[:n_val], order[n_val:]
    x_train, y_train = pooled[train_ids], labels[train_ids]
    x_val, y_val = pooled[val_ids], labels[val_ids]

    mean = x_train.mean(axis=0, keepdims=True)
    std = x_train.std(axis=0, keepdims=True)
    std = np.maximum(std, 1e-3)
    x_train = (x_train - mean) / std
    x_val = (x_val - mean) / std
    print(f"train={len(train_ids)} val={len(val_ids)} features={x_train.shape[1]}",
          flush=True)

    inputs = k.Input((x_train.shape[1],))
    x = k.layers.Dense(256, activation="relu")(inputs)
    x = k.layers.Dropout(0.2)(x)
    outputs = k.layers.Dense(120)(x)
    model = k.Model(inputs, outputs)
    model.compile(
        optimizer=k.optimizers.AdamW(learning_rate=1e-3, weight_decay=1e-4),
        loss=k.losses.SparseCategoricalCrossentropy(from_logits=True),
        metrics=[k.metrics.SparseCategoricalAccuracy()],
    )

    callbacks = [
        k.callbacks.EarlyStopping(monitor="val_sparse_categorical_accuracy",
                                  patience=4, mode="max",
                                  restore_best_weights=True),
        k.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                      patience=2, min_lr=1e-5),
    ]
    model.fit(x_train, y_train, validation_data=(x_val, y_val),
              batch_size=BATCH_SIZE, epochs=EPOCHS, callbacks=callbacks,
              verbose=1)
    loss, accuracy = model.evaluate(x_val, y_val, verbose=0)
    print(f"val_loss={loss:.4f} val_accuracy={accuracy:.4f}", flush=True)
    print(f"elapsed={time.perf_counter() - start_time:.1f}s", flush=True)


if __name__ == "__main__":
    main()
