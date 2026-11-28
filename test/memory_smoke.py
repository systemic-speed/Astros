"""Small synthetic smoke test for context-memory adaptation.

Run this on Kaggle/Colab when you want to verify the implementation; it does
not download any datasets.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import keras as k
import numpy as np

from src.astrocyte import AstroMod

rng = np.random.default_rng(0)
x = rng.normal(size=(256, 8)).astype("float32")
y = (np.argmax(x[:, :3], axis=-1)).astype("int32")

inputs = k.Input((8,))
h = k.layers.Dense(16, activation="relu", name="features")(inputs)
outputs = k.layers.Dense(3, name="logits")(h)
base = k.Model(inputs, outputs)
base.compile(k.optimizers.Adam(1e-3),
             k.losses.SparseCategoricalCrossentropy(from_logits=True),
             metrics=["accuracy"])
base.fit(x, y, batch_size=32, epochs=1, verbose=0)

adaptive = AstroMod.adapt(
    base, outputs=3, task="classification", target="features",
    ctx="both", memory=4, mem_reg=1e-4, sides="ab", where="weights",
    lr=1e-3,
)
adaptive.fit(x, y, batch_size=32, epochs=1, verbose=0)

plain = AstroMod.collapse(adaptive, base, x[:64], inplace=False)
print("base:", base.evaluate(x, y, verbose=0))
print("adaptive:", adaptive.evaluate(x, y, verbose=0))
print("collapsed:", plain.evaluate(x, y, verbose=0))
