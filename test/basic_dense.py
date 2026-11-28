import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import keras
from src.astrocyte import AstroMod

(x_tr, y_tr), (x_te, y_te) = keras.datasets.california_housing.load_data("large", seed = 42)

y_tr /= 100000.
y_te /= 100000.

val_split_idx = int(len(x_tr) * 0.8)
norm = keras.layers.Normalization()
norm.adapt(x_tr[:val_split_idx])

inp = keras.Input((x_tr.shape[1], ))
x = norm(inp)
x = keras.layers.Dense(32, "relu")(x)
x = keras.layers.Dense(16, "relu")(x)
x = keras.layers.Dense(1)(x)

m = keras.Model(inputs = inp, outputs = x)
m.compile(loss = "mse", metrics = ["mae"])

callbacks = [keras.callbacks.EarlyStopping(patience=10, restore_best_weights = True),
             keras.callbacks.ReduceLROnPlateau(min_lr = 1e-9, patience=5)]

m.fit(x_tr, y_tr, 64, 100, validation_split=0.2, callbacks=callbacks)
m.evaluate(x_te, y_te)

m.trainable = False
m_astro = AstroMod.adapt(pre = m, outputs = 1, task = "regression", ctx = "prev",
                         reg = 1e-4, where = "weights", sides = "ab",
                         memory = 8, mem_reg = 1e-4, lr = 1e-3)
m_astro.summary()

m_astro.fit(x_tr, y_tr, 64, 100, validation_split=0.2, callbacks=callbacks)
m_astro.evaluate(x_te, y_te)

plain = AstroMod.collapse(m_astro, m, x_tr[:512], inplace=False)
plain.evaluate(x_te, y_te)