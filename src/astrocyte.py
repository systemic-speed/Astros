from keras import layers, ops
import keras as k
import numpy as np
from typing import Literal

LOSS = {
    "classification": (k.losses.SparseCategoricalCrossentropy(from_logits = True), ["accuracy"]),
    "regression": (k.losses.MeanSquaredError(), ["accuracy"]),
    "multilabel": (k.losses.BinaryCrossentropy(from_logits=True), ["accuracy"])
    }

def pool(tensor):
    return ops.mean(tensor, axis=list(range(1, len(tensor.shape) - 1))) if len(tensor.shape) > 2 else tensor

class AstroMod(layers.Layer):
    def __init__(self, units: int, activation = None, kernel = None, bias = None, hidden: int = 8, domain: int = 1,
                 reg = 0.0, where: Literal["weights", "outputs"] = "weights" , sides: Literal["b", "ab"] = "b", **kwargs):

        super().__init__(**kwargs)
        self.units = units
        self.act = k.activations.get(activation)
        self._kernel = kernel
        self._bias = bias
        self.hidden = hidden
        self.domain = domain
        self.reg = reg
        self.where = where
        self.sides = sides

    def build(self, input_shape):
        self.n = input_shape[0][-1]

        self.W = self.add_weight(shape = (self.n, self.units), initializer = "glorot_uniform", trainable = False, name = "W")
        self.B = self.add_weight(shape = (self.units, ), initializer = "zeroes", trainable = False, name = "B")

        self.up_b = layers.Dense((self.units + self.domain - 1) // self.domain, kernel_initializer="zeroes")
        self.down = layers.Dense(self.hidden, "relu")

        self.down.build(input_shape[-1])
        self.up_b.build((None, self.hidden))

        self.two_side = self.where == "weights" and self.sides == "ab"

        if self.two_side:
            self.up_a = layers.Dense(self.n // self.domain, kernel_initializer="zeros")
            self.up_a.build((None, self.hidden))

        if self._kernel is not None:
            self.W.assign(self._kernel)
            self.B.assign(self._bias)

    def spread(self, gate, size):
        return ops.repeat(gate, self.domain, -1)[..., :size] if self.domain > 1 else gate #type: ignore

    def mods(self, ctx):
        c = self.down(ctx)
        b = self.spread(2. * ops.sigmoid(self.up_b(c)), self.units) #type: ignore
        a = self.spread(2. * ops.sigmoid(self.up_a(c)), self.n) if self.two_side else None #type: ignore

        return a, b

    def call(self, inputs):
        x, ctx = inputs
        a, b = self.mods(ctx)

        if self.reg:
            self.add_loss(self.reg * (ops.mean((b - 1.0)**2) + ops.mean((a - 1.0)**2 if a is not None else 0))) #type: ignore

        if self.where == "weights":
            return self.act(ops.matmul((x if a is not None else x*a), self.W) * b + self.B) #type: ignore
        return self.act(ops.matmul(x, self.W) + self.B) * b  #type: ignore

    def get_config(self):
        c = super().get_config()
        c.update(units=self.units, activation=k.activations.serialize(self.act), hidden=self.hidden,
                 domain=self.domain, reg=self.reg, where=self.where, sides=self.sides)
        return c

    @classmethod
    def adapt(cls, pre: k.Model, outputs: int, task: Literal["classification", "regression", "multilabel"] = "classification", 
              target = None, ctx: Literal["input", "prev", "both"] = "both", hidden: int = 8, domain: int = 1,
              reg = 0.0, where: Literal["weights", "outputs"] = "weights" , sides: Literal["b", "ab"] = "b", lr = 1e-3):

        body: list = [l for l in pre.layers if not isinstance(l, k.layers.InputLayer)]

        if not target:
            target = max(i for i, l in enumerate(body[:-1]) if l.weights)

        inp = k.Input((pre.input_shape[1:]))
        h = inp

        for i, l in enumerate(body[:-1]):
            if i == target:
                k_1, b = [np.array(ops.convert_to_numpy(v)) for v in l.weights]

                c = {"input": lambda: pool(inp), "prev": lambda: pool(h), "both": lambda: ops.concatenate([pool(inp), pool(h)], axis=-1)}[ctx]()
                h = cls(l.units, l.activation, k_1, b, hidden, domain, reg, where, sides)([h, c])

            else:
                f = l.__class__.from_config(l.get_config())
                y = f(h)
                f.set_weights(l.get_weights())
                f.trainable = False
                h = y

        head = layers.Dense(outputs)
        m = k.Model(inputs = inp, outputs = head(h))
        k_1, b = [np.array(ops.convert_to_numpy(v)) for v in body[-1].weights]
        hk, hb = [np.array(ops.convert_to_numpy(v)) for v in head.weights]
        if k_1.shape[0] == hk.shape[0]:
            n = min(k_1.shape[1], hk.shape[1])
            hk[:, :n] = k_1[:, :n]
            hb[:n] = b[:n]
            head.set_weights([hk, hb])
        
        loss, metrics = LOSS[task]
        m.compile(k.optimizers.Adam(lr), loss, metrics = metrics)
        return m