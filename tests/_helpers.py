"""Shared helpers for the cytos test scripts."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ.setdefault("KERAS_BACKEND", "torch")

import keras as k  # noqa: E402
import numpy as np  # noqa: E402


def make_data(n: int = 128, dim: int = 8, classes: int = 3, seed: int = 0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, dim)).astype("float32")
    y = x[:, :classes].argmax(axis=-1).astype("int32")
    return x, y, rng


def make_base(dim: int = 8, hidden: int = 12, classes: int = 3):
    k.utils.set_random_seed(0)
    inputs = k.Input((dim,))
    hidden_tensor = k.layers.Dense(hidden, activation="relu", name="features")(inputs)
    outputs = k.layers.Dense(classes, name="logits")(hidden_tensor)
    return k.Model(inputs, outputs)
