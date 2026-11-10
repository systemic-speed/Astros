import keras

(x_tr, y_tr), (x_te, y_te) = keras.datasets.california_housing.load_data("large", seed = 42)

y_tr /= 100000.
y_te /= 100000.

val_split_idx = int(len(x_tr) * 0.8)
norm = keras.layers.Normalization()
norm.adapt(x_tr[:val_split_idx])

inp = keras.Input((x_tr.shape[1], ))
x = norm(inp)
x = keras.layers.Dense(128, "relu")(x)
x = keras.layers.Dense(64, "relu")(x)
x = keras.layers.Dense(32, "relu")(x)
x = keras.layers.Dense(16, "relu")(x)
x = keras.layers.Dense(8, "relu")(x)
x = keras.layers.Dense(1)(x)

m = keras.Model(inputs = inp, outputs = x)
m.compile(loss = "mse", metrics = ["mae"])

callbacks = [keras.callbacks.EarlyStopping(patience=10, restore_best_weights = True),
             keras.callbacks.ReduceLROnPlateau(min_lr = 1e-9, patience=5)]

m.fit(x_tr, y_tr, 64, 100, validation_split=0.2, callbacks=callbacks)
m.evaluate(x_te, y_te)