"""Parameter-efficient adaptation for Keras models.

The idea is to keep a pretrained model intact and replace selected linear
layers with an :class:`AstroMod`.  The replacement starts out as an exact copy
of the original layer (all gates are zero-initialised) and learns small
input/output modulation vectors from a context summary.  Once trained,
:meth:`AstroMod.collapse` folds those modulations back into ordinary layers so
the result can be deployed without this package.

With ``memory > 0``, the small gate MLP is replaced by attention over a bank
of learned context prototypes.  Each prototype stores a gate vector, and the
current context retrieves a soft mixture of them.  This gives one adapted
layer several task-specific behaviours without duplicating the backbone.
"""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import keras as k
import numpy as np
from keras import layers, ops
from keras.saving import register_keras_serializable

Context = Literal["input", "prev", "both", "grid", "all"]
Task = Literal["classification", "regression", "multilabel"]
Where = Literal["weights", "outputs"]
Sides = Literal["b", "ab"]

SUPPORTED = {"Dense", "EinsumDense", "Conv1D", "Conv2D", "Conv3D"}
CONTEXTS = ("input", "prev", "both", "grid", "all")
TASKS = ("classification", "regression", "multilabel")


def _array(value: Any) -> np.ndarray:
    """Convert a backend tensor/variable into a NumPy array."""
    return np.asarray(ops.convert_to_numpy(value))


def _mean_array(value: Any) -> np.ndarray | None:
    """Average a gate over the batch, in float32 for NumPy friendliness."""
    if value is None:
        return None
    return np.asarray(ops.convert_to_numpy(ops.cast(value, "float32"))).mean(axis=0)


def _loss_metrics(task: Task) -> tuple[Any, list[Any]]:
    """Return *fresh* loss and metric objects (never share metric state)."""
    if task == "classification":
        return (k.losses.SparseCategoricalCrossentropy(from_logits=True),
                [k.metrics.SparseCategoricalAccuracy()])
    if task == "regression":
        return k.losses.MeanSquaredError(), [k.metrics.MeanAbsoluteError()]
    if task == "multilabel":
        return (k.losses.BinaryCrossentropy(from_logits=True),
                [k.metrics.BinaryAccuracy(threshold=0.0)])
    raise ValueError(f"unknown task {task!r}; expected one of {TASKS}")


def pool(tensor: Any, mode: Literal["mean", "meanmax"] = "mean") -> Any:
    """Reduce all spatial/temporal axes to a per-channel summary.

    ``meanmax`` concatenates the mean and max summaries, which is useful when
    the context needs both average and peak activation information.
    """
    rank = len(tensor.shape)
    if rank <= 2:
        return tensor
    axes = list(range(1, rank - 1))
    mean = ops.mean(tensor, axis=axes)
    if mode == "mean":
        return mean
    if mode == "meanmax":
        return ops.concatenate([mean, ops.max(tensor, axis=axes)], axis=-1)
    raise ValueError(f"unknown pooling mode {mode!r}; use 'mean' or 'meanmax'")


def grid(tensor: Any, size: int = 8) -> Any:
    """Coarsen a spatial tensor into a flat grid context.

    Falls back to :func:`pool` for non-spatial tensors or when spatial dims are
    dynamic (unknown at build time).
    """
    rank = len(tensor.shape)
    if rank <= 2:
        return tensor
    spatial = tensor.shape[1:-1]
    if any(dim is None for dim in spatial) or size < 1:
        return pool(tensor)
    pool_size = [max(1, math.ceil(int(dim) / size)) for dim in spatial]
    pooling = {3: layers.AveragePooling1D,
               4: layers.AveragePooling2D,
               5: layers.AveragePooling3D}
    if rank not in pooling:
        return pool(tensor)
    coarsened = pooling[rank](pool_size[0], padding="same")(tensor)
    return layers.Flatten()(coarsened)


def lift(gate: Any, rank: int) -> Any:
    """Broadcast a ``(batch, features)`` gate to ``rank`` dimensions."""
    for _ in range(max(0, rank - 2)):
        gate = ops.expand_dims(gate, 1)
    return gate


def _context(mode: Context, inputs: Any, previous: Any,
             pool_mode: Literal["mean", "meanmax"], grid_size: int) -> Any:
    if mode == "input":
        return pool(inputs, pool_mode)
    if mode == "prev":
        return pool(previous, pool_mode)
    if mode == "both":
        return ops.concatenate([pool(inputs, pool_mode),
                                pool(previous, pool_mode)], axis=-1)
    if mode == "grid":
        return grid(inputs, grid_size)
    if mode == "all":
        return ops.concatenate([grid(inputs, grid_size),
                                pool(previous, pool_mode)], axis=-1)
    raise ValueError(f"unknown context {mode!r}; expected one of {CONTEXTS}")


def _functional(model: k.Model) -> k.Model:
    """Return a Functional view of a built Model or Sequential model."""
    if not isinstance(model, k.Model):
        raise TypeError("expected a keras.Model instance")
    if not getattr(model, "inputs", None) or not getattr(model, "outputs", None):
        raise ValueError("subclassed models are not supported; adapt a Functional "
                         "or built Sequential model")
    if isinstance(model, k.Sequential):
        return k.Model(inputs=model.inputs, outputs=model.outputs)
    return model


def _body_layers(model: k.Model) -> list[layers.Layer]:
    return [layer for layer in model.layers
            if not isinstance(layer, layers.InputLayer)]


def _output_head(model: k.Model) -> layers.Dense:
    weighted = [layer for layer in _body_layers(model) if layer.weights]
    heads = [layer for layer in reversed(weighted)
             if isinstance(layer, layers.Dense)]
    if not heads:
        raise ValueError("model must end in a Dense (logits) layer")
    return heads[0]


def _kernel_bias(layer: layers.Layer) -> tuple[np.ndarray, np.ndarray | None]:
    weights = [_array(value) for value in layer.weights]
    if len(weights) == 1:
        return weights[0], None
    if len(weights) == 2:
        return weights[0], weights[1]
    raise ValueError(f"cannot adapt {layer.name}: expected a kernel and optional "
                     f"bias, got {len(weights)} weights")


def _activation_name(layer: layers.Layer) -> Any:
    return layer.get_config().get("activation", "linear")


def _copy_dense_weights(source: layers.Dense, target: layers.Dense) -> None:
    """Copy overlapping rows/columns when the number of classes changes."""
    src = [_array(value) for value in source.weights]
    dst = [np.zeros_like(_array(value)) for value in target.weights]
    rows = min(src[0].shape[0], dst[0].shape[0])
    cols = min(src[0].shape[1], dst[0].shape[1])
    dst[0][:rows, :cols] = src[0][:rows, :cols]
    if len(src) > 1 and len(dst) > 1:
        dst[1][:cols] = src[1][:cols]
    target.set_weights(dst)


def _get_layer(model: k.Model, name: str) -> layers.Layer | None:
    try:
        return model.get_layer(name=name)
    except (ValueError, KeyError):
        return None


def _resolve_targets(body: list[layers.Layer], target: Any) -> list[layers.Layer]:
    if target is None:
        weighted = [layer for layer in body if layer.weights]
        if not weighted:
            raise ValueError("no weighted layers available for adaptation")
        return [weighted[-1]]

    specs = list(target) if isinstance(target, (list, tuple)) else [target]
    selected: list[layers.Layer] = []
    for spec in specs:
        if isinstance(spec, int):
            index = spec + len(body) if spec < 0 else spec
            if not 0 <= index < len(body):
                raise ValueError(f"target index {spec} out of range")
            layer = body[index]
        elif isinstance(spec, str):
            matches = [candidate for candidate in body if candidate.name == spec]
            if not matches:
                raise ValueError(f"no layer named {spec!r} in the model body")
            layer = matches[0]
        else:
            raise TypeError("target must be None, an int, a layer name, or a "
                            "list of those")
        if layer not in selected:
            selected.append(layer)
    if not selected:
        raise ValueError("no layers selected for adaptation")
    return selected


@register_keras_serializable(package="cytos")
class ConstScale(layers.Layer):
    """Multiply the last axis by a fixed vector (used when collapsing)."""

    def __init__(self, scale: Sequence[float], **kwargs: Any):
        super().__init__(**kwargs)
        self.scale = np.asarray(scale, dtype="float32")

    def call(self, inputs: Any) -> Any:
        return inputs * ops.convert_to_tensor(self.scale, dtype=inputs.dtype)

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update(scale=self.scale.tolist())
        return config


@register_keras_serializable(package="cytos")
class AstroMod(layers.Layer):
    """A frozen linear layer wrapped with learnable context-driven gates.

    ``a`` gates the layer input, ``b`` gates the output (before the activation
    in ``weights`` mode, after it in ``outputs`` mode) and ``s`` is an additive
    shift.  Every gate is zero-initialised, so adaptation starts as identity.

    When ``memory`` is positive, gates are read out of learned context slots
    instead of a plain MLP head.  ``mem_reg`` adds orthogonality and entropy
    terms so the slots specialise instead of collapsing to one mode.
    """

    def __init__(self, kind: str, cfg: dict[str, Any], kernel: np.ndarray | None = None,
                 bias: np.ndarray | None = None, hidden: int = 8, domain: int = 1,
                 reg: float = 0.0, where: Where = "weights", sides: Sides = "b",
                 experts: int = 0, memory: int = 0, mem_reg: float = 0.0,
                 slot_noise: float = 0.0,
                  demod: bool = False, side: bool = False,
                 gate: bool = True, train_base: bool = False, gate_scale: float = 2.0,
                 target_name: str | None = None, target_index: int | None = None,
                 **kwargs: Any):
        super().__init__(**kwargs)
        if kind not in SUPPORTED:
            raise ValueError(f"unsupported layer kind {kind!r}; expected {sorted(SUPPORTED)}")
        if hidden < 1 or domain < 1:
            raise ValueError("hidden and domain must be positive integers")
        if where not in ("weights", "outputs"):
            raise ValueError("where must be 'weights' or 'outputs'")
        if sides not in ("b", "ab"):
            raise ValueError("sides must be 'b' or 'ab'")
        if demod and where != "weights":
            raise ValueError("demod requires where='weights'")
        if not gate and not side:
            raise ValueError("gate and side cannot both be disabled")
        if memory < 0:
            raise ValueError("memory must be non-negative")
        if memory and experts:
            raise ValueError("use either memory or experts, not both")

        self.kind = kind
        self.cfg = dict(cfg)
        self.units = self.cfg.get("units", self.cfg.get("filters"))
        if self.units is None:
            raise ValueError(f"{kind} config must define units or filters")
        self.act = k.activations.get(self.cfg.get("activation") or "linear")
        self._kernel = kernel
        self._bias = bias
        self.hidden = int(hidden)
        self.domain = int(domain)
        self.reg = float(reg)
        self.where = where
        self.sides = sides
        self.experts = int(experts)
        self.memory = int(memory)
        self.mem_reg = float(mem_reg)
        self.slot_noise = float(slot_noise)
        self.demod = bool(demod)
        self.side = bool(side)
        self.gate = bool(gate)
        self.train_base = bool(train_base)
        self.gate_scale = float(gate_scale)
        self.target_name = target_name
        self.target_index = target_index
        self.index = target_index

    def build(self, input_shape: Any) -> None:
        xs, cs = input_shape
        if xs[-1] is None or cs[-1] is None:
            raise ValueError("AstroMod needs a known last dimension for x and context")
        if self.cfg.get("data_format", "channels_last") != "channels_last":
            raise ValueError("only channels_last convolutions are supported")

        cfg = {key: value for key, value in self.cfg.items() if key != "name"}
        cfg.update(activation="linear", use_bias=False)
        self.lin = getattr(layers, self.kind).from_config(cfg)
        self.lin.build(xs)
        self.lin.trainable = self.train_base

        self.B = self.add_weight(shape=(self.units,), initializer="zeros",
                                 trainable=False, name="B")
        if self._bias is not None:
            self.B.assign(_array(self._bias))
        if self._kernel is not None:
            self.lin.kernel.assign(_array(self._kernel))

        # Grouped convolutions couple channel groups; leave them ungated so the
        # gates can still be folded back into the kernel by collapse().
        grouped = self.kind.startswith("Conv") and self.cfg.get("groups", 1) > 1
        if grouped and (self.sides == "ab" or self.demod):
            raise ValueError("input gates/demod are not supported for grouped convolutions")

        self.n = xs[-1]
        self.two_side = self.gate and (self.sides == "ab" or self.demod)
        self.one_side = self.gate and not self.demod
        nb = (self.units + self.domain - 1) // self.domain #type: ignore
        na = (self.n + self.domain - 1) // self.domain

        self.down = layers.Dense(self.hidden, activation="relu")
        self.down.build(cs)

        if self.memory:
            # Identical zero slots get no routing gradient; a little noise breaks
            # the symmetry at the cost of starting only near identity.
            slot_init = (k.initializers.RandomNormal(stddev=self.slot_noise)
                         if self.slot_noise else "zeros")
            self.keys = self.add_weight(shape=(self.memory, self.hidden),
                                        initializer="glorot_uniform", name="mem_keys")
            if self.gate and self.one_side:
                self.mem_b = self.add_weight(shape=(self.memory, nb),
                                             initializer=slot_init, name="mem_b")
            if self.gate and self.two_side:
                self.mem_a = self.add_weight(shape=(self.memory, na),
                                             initializer=slot_init, name="mem_a")
            if self.side:
                self.mem_s = self.add_weight(shape=(self.memory, self.units),
                                             initializer=slot_init, name="mem_s")

        # Memory retrieval replaces the expert router and the plain gate MLPs.
        # Creating them anyway leaves dead variables with no gradients.
        if self.gate and self.experts and not self.memory:
            self.router = layers.Dense(self.experts)
            self.router.build((None, self.hidden))
            if self.one_side:
                self.zb = self.add_weight(shape=(self.experts, nb),
                                          initializer="zeros", name="zb")
            if self.two_side:
                self.za = self.add_weight(shape=(self.experts, na),
                                          initializer="zeros", name="za")
        elif self.gate and not self.memory:
            if self.one_side:
                self.up_b = layers.Dense(nb, kernel_initializer="zeros")
                self.up_b.build((None, self.hidden))
            if self.two_side:
                self.up_a = layers.Dense(na, kernel_initializer="zeros")
                self.up_a.build((None, self.hidden))

        if self.side and not self.memory:
            self.up_s = layers.Dense(self.units, kernel_initializer="zeros")
            self.up_s.build((None, self.hidden))

        if self.demod and _array(self.lin.kernel).shape[-2] != self.n:
            raise ValueError("demod kernel input dimension does not match the gate size")

    def spread(self, gate: Any, size: int) -> Any:
        if self.domain == 1:
            return gate
        return ops.repeat(gate, self.domain, axis=-1)[..., :size] #type: ignore

    def _attention(self, ctx: Any, regularize: bool = False) -> Any:
        """Retrieve a soft mixture of context-memory slots."""
        query = self.down(ctx)
        logits = ops.matmul(query, ops.transpose(self.keys)) / math.sqrt(self.hidden) #type: ignore
        weights = ops.softmax(logits, axis=-1)
        if regularize and self.mem_reg:
            gram = ops.cast(ops.matmul(self.keys, ops.transpose(self.keys)), "float32")
            eye = ops.cast(ops.eye(self.memory), "float32")
            self.add_loss(self.mem_reg * ops.mean((gram - eye) ** 2)) #type: ignore
            # Entropy of the batch-averaged routing: balances slot usage while
            # still letting each example pick a sharp mixture.
            usage = ops.mean(weights, axis=0) #type: ignore
            entropy = -ops.sum(usage * ops.log(usage + 1e-8)) #type: ignore
            self.add_loss(-self.mem_reg * entropy) #type: ignore
        return weights

    def mods(self, ctx: Any, pi: Any = None) -> tuple[Any | None, Any | None]:
        """Compute the input gate ``a`` and output gate ``b`` for ``ctx``."""
        if not self.gate:
            return None, None
        a = b = None
        if self.memory:
            if pi is None:
                pi = self._attention(ctx)
            if self.two_side:
                a = self.spread(ops.matmul(pi, self.gate_scale *
                                           ops.sigmoid(self.mem_a)), self.n) #type: ignore
            if self.one_side:
                b = self.spread(ops.matmul(pi, self.gate_scale *
                                           ops.sigmoid(self.mem_b)), self.units) #type: ignore
        elif self.experts:
            c = self.down(ctx)
            pi = ops.softmax(self.router(c), axis=-1)
            if self.two_side:
                a = self.spread(ops.matmul(pi, self.gate_scale *
                                           ops.sigmoid(self.za)), self.n) #type: ignore
            if self.one_side:
                b = self.spread(ops.matmul(pi, self.gate_scale *
                                           ops.sigmoid(self.zb)), self.units) #type: ignore
        else:
            c = self.down(ctx)
            if self.two_side:
                a = self.spread(self.gate_scale * ops.sigmoid(self.up_a(c)), self.n) #type: ignore
            if self.one_side:
                b = self.spread(self.gate_scale * ops.sigmoid(self.up_b(c)), self.units) #type: ignore

        if self.demod:
            sq = self.lin.kernel ** 2
            if len(sq.shape) > 2:
                sq = ops.sum(sq, axis=tuple(range(len(sq.shape) - 2)))
            sq = ops.cast(sq, "float32")
            a = ops.cast(a, "float32")
            norm = ops.sqrt(ops.sum(sq, axis=0) + 1e-8) #type: ignore
            b = norm / ops.sqrt(ops.matmul(a * a, sq) + 1e-8) #type: ignore
        return a, b

    def shift(self, ctx: Any, pi: Any = None) -> Any | None:
        if not self.side:
            return None
        if self.memory:
            if pi is None:
                pi = self._attention(ctx)
            return ops.matmul(pi, self.mem_s)
        return self.up_s(self.down(ctx))

    def call(self, inputs: Any, training: bool | None = None) -> Any:
        x, ctx = inputs
        pi = self._attention(ctx, regularize=True) if self.memory else None
        a, b = self.mods(ctx, pi)
        shift = self.shift(ctx, pi)
        rank = len(x.shape)

        if self.reg:
            terms = [ops.mean((gate - 1.0) ** 2)
                     for gate in (a, b) if gate is not None]
            if terms:
                self.add_loss(self.reg * sum(terms)) #type: ignore

        if a is not None:
            x = x * lift(a, rank)
        z = self.lin(x)
        if self.where == "weights" and b is not None:
            z = z * lift(b, rank)
        z = z + self.B + (0.0 if shift is None else lift(shift, rank))
        if self.act is not None:
            z = self.act(z)
        if self.where == "outputs" and b is not None:
            z = z * lift(b, rank)
        return z

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update(kind=self.kind, cfg=self.cfg, hidden=self.hidden,
                      domain=self.domain, reg=self.reg, where=self.where,
                      sides=self.sides, experts=self.experts, memory=self.memory,
                      mem_reg=self.mem_reg, slot_noise=self.slot_noise,
                      demod=self.demod, side=self.side,
                      gate=self.gate, train_base=self.train_base,
                      gate_scale=self.gate_scale, target_name=self.target_name,
                      target_index=self.target_index)
        return config

    @classmethod
    def adapt(cls, pre: k.Model, outputs: int,
              task: Task = "classification", target: Any = None,
              ctx: Context = "both", pool_mode: Literal["mean", "meanmax"] = "mean",
              grid_size: int = 8, hidden: int = 8, domain: int = 1, reg: float = 0.0,
              where: Where = "weights", sides: Sides = "b", experts: int = 0,
              memory: int = 0, mem_reg: float = 0.0, slot_noise: float = 0.0,
              demod: bool = False, side: bool = False, gate: bool = True,
              train_base: bool = False, gate_scale: float = 2.0,
              lr: float = 1e-3) -> k.Model:
        """Freeze ``pre`` and insert adaptive layers at ``target`` locations.

        ``target`` may be a layer index, a layer name, or a list of either.
        By default the last weighted layer before the Dense head is adapted.
        Graph topology is preserved, so residual branches and layers after the
        head (e.g. Softmax) are kept.  Set ``memory > 0`` for context-slot
        retrieval instead of a plain gate MLP.
        """
        source = _functional(pre)
        if len(source.inputs) != 1 or len(source.outputs) != 1:
            raise ValueError("adapt currently supports single-input, single-output models")
        if ctx not in CONTEXTS:
            raise ValueError(f"unknown context {ctx!r}; expected one of {CONTEXTS}")

        body = _body_layers(source)
        head = _output_head(source)
        body = body[:body.index(head)]
        targets = _resolve_targets(body, target)
        target_names = {layer.name for layer in targets}
        head_name = head.name
        originals = {layer.name: layer for layer in targets}

        inputs = k.Input(shape=source.inputs[0].shape[1:])
        astro: dict[str, AstroMod] = {}
        new_head: list[layers.Dense | None] = [None]

        def clone_function(layer: layers.Layer) -> layers.Layer:
            return layer.__class__.from_config(layer.get_config())

        def call_function(layer: layers.Layer, *args: Any, **kwargs: Any) -> Any:
            if isinstance(layer, layers.InputLayer):
                return layer(*args, **kwargs)
            name = layer.name
            if name in target_names:
                if name not in astro:
                    original = originals[name]
                    kernel, bias = _kernel_bias(original)
                    astro[name] = cls(
                        kind=original.__class__.__name__, cfg=original.get_config(),
                        kernel=kernel, bias=bias, hidden=hidden, domain=domain,
                        reg=reg, where=where, sides=sides, experts=experts,
                        memory=memory, mem_reg=mem_reg, slot_noise=slot_noise,
                        demod=demod, side=side, gate=gate, train_base=train_base,
                        gate_scale=gate_scale, target_name=name,
                        target_index=source.layers.index(original))
                previous = args[0]
                if isinstance(previous, (list, tuple)):
                    raise ValueError("multi-input layers cannot be adapted")
                context = _context(ctx, inputs, previous, pool_mode, grid_size)
                return astro[name]([previous, context])
            if name == head_name:
                dense = layers.Dense(outputs, activation=_activation_name(head),
                                     name=head_name + "_adapted")
                result = dense(*args, **kwargs)
                _copy_dense_weights(head, dense)
                new_head[0] = dense
                return result
            return layer(*args, **kwargs)

        # Keras 3 expects input_tensors to mirror model.input's structure.  For
        # a single-input model that is a bare KerasTensor, not a one-element list.
        adapted = k.models.clone_model(source, input_tensors=inputs,
                                       clone_function=clone_function,
                                       call_function=call_function)
        if new_head[0] is None:
            raise ValueError("the output head was not reached while cloning the model")

        for original in _body_layers(source):
            if original.name in target_names or original.name == head_name:
                continue
            clone = _get_layer(adapted, original.name)
            if clone is None:
                continue
            if original.weights:
                clone.set_weights([_array(value) for value in original.weights])
            if hasattr(clone, "finalize_state"):
                clone.finalize_state()
            clone.trainable = False

        adapted._astro_head_name = head_name  # type: ignore[attr-defined]
        adapted._astro_target_names = sorted(target_names)  # type: ignore[attr-defined]
        adapted._astro_task = task  # type: ignore[attr-defined]
        loss, metrics = _loss_metrics(task)
        adapted.compile(optimizer=k.optimizers.Adam(lr), loss=loss,
                        metrics=metrics)
        return adapted

    @classmethod
    def routing(cls, m: k.Model, x: Any, batch_size: int = 256) -> np.ndarray:
        """Slot-retrieval weights ``(len(x), memory)`` of the first memory layer."""
        layer = next((l for l in m.layers if isinstance(l, cls) and l.memory), None)
        if layer is None:
            raise ValueError("no AstroMod layer with memory > 0 found")
        context_model = k.Model(inputs=m.inputs, outputs=layer.input[1])
        context = context_model.predict(x, batch_size=batch_size, verbose="0")
        return _array(layer._attention(context))

    @classmethod
    def collapse_slots(cls, m: k.Model, pre: k.Model, x: Any, batch_size: int = 32):
        """Hard-routing collapse: one plain model per top-routed slot.

        Returns ``(models, predict)``; ``predict(x_new)`` routes each example to
        its top slot's model.  Slots absent from ``x`` fall back to the most
        common one.  Needs ``x`` as a NumPy array.
        """
        top = cls.routing(m, x, batch_size).argmax(-1)
        models = {int(slot): cls.collapse(m, pre, x[top == slot], batch_size=batch_size)
                  for slot in np.unique(top)}
        fallback = models[int(np.bincount(top).argmax())]

        def predict(x_new: Any) -> np.ndarray:
            slots = cls.routing(m, x_new, batch_size).argmax(-1)
            out = None
            for slot in np.unique(slots):
                rows = slots == slot
                part = models.get(int(slot), fallback).predict(
                    x_new[rows], batch_size=batch_size, verbose="0")
                if out is None:
                    out = np.zeros((len(x_new), part.shape[-1]), part.dtype)
                out[rows] = part
            return out

        return models, predict

    @classmethod
    def collapse(cls, m: k.Model, pre: k.Model, x: Any, inplace: bool = False,
                 batch_size: int = 32) -> k.Model:
        """Fold trained gates into ordinary layers and return a plain model.

        Gates are averaged over ``x``.  ``where='outputs'`` gates are kept as a
        small fixed scaling layer because they are applied after the
        activation and cannot in general be folded into the kernel.
        """
        adapted_layers = [layer for layer in m.layers if isinstance(layer, cls)]
        if not adapted_layers:
            raise ValueError("no AstroMod layers found in the adapted model")

        source = _functional(pre)
        pre_head = _output_head(source)
        head_name = getattr(m, "_astro_head_name", pre_head.name)
        model_head = _output_head(m)

        folded: dict[str, tuple[np.ndarray, np.ndarray | None,
                                np.ndarray | None, bool]] = {}
        structural_change = model_head.units != pre_head.units

        context_model = k.Model(inputs=m.inputs,
                                outputs=[layer.input[1] for layer in adapted_layers])
        contexts = context_model.predict(x, batch_size=batch_size, verbose="0")
        if len(adapted_layers) == 1:
            contexts = [contexts]

        for layer, context in zip(adapted_layers, contexts):
            name = layer.target_name or next(
                (candidate.name for candidate in _body_layers(source)
                 if candidate.name == layer.name), None)
            if name is None or name not in [l.name for l in _body_layers(source)]:
                raise ValueError("cannot map an AstroMod layer back to the source model")

            pi = layer._attention(context) if layer.memory else None
            a, b = layer.mods(context, pi)
            shift = layer.shift(context, pi)
            a = _mean_array(a)
            b = _mean_array(b)
            shift = _mean_array(shift)

            kernel = _array(layer.lin.kernel).copy()
            bias = _array(layer.B).copy()
            if a is not None:
                kernel = kernel * a.reshape([1] * (kernel.ndim - 2) + [-1, 1])
            post_scale = None
            if b is not None:
                if layer.where == "outputs":
                    post_scale = b
                    structural_change = True
                else:
                    kernel = kernel * b.reshape([1] * (kernel.ndim - 1) + [-1])
            if shift is not None:
                bias = bias + shift
            has_bias = bool(layer.cfg.get("use_bias", True))
            force_bias = not has_bias and shift is not None
            if force_bias:
                structural_change = True
            folded[name] = (kernel, None if not has_bias and not force_bias else bias,
                            post_scale, force_bias)

        if inplace and not structural_change:
            for name, (kernel, bias, _, _) in folded.items():
                source.get_layer(name).set_weights(
                    [kernel] if bias is None else [kernel, bias])
            pre_head.set_weights([_array(value) for value in model_head.weights])
            return pre

        inputs = k.Input(shape=source.inputs[0].shape[1:])

        def call_function(layer: layers.Layer, *args: Any, **kwargs: Any) -> Any:
            if isinstance(layer, layers.InputLayer):
                return layer(*args, **kwargs)
            name = layer.name
            if name in folded:
                kernel, bias, scale, force_bias = folded[name]
                plain = layer
                if force_bias:
                    cfg = dict(layer.get_config())
                    cfg["use_bias"] = True
                    plain = layer.__class__.from_config(cfg)
                result = plain(*args, **kwargs)
                plain.set_weights([kernel] if bias is None else [kernel, bias])
                if scale is not None:
                    result = ConstScale(scale)(result) #type: ignore
                return result
            if name == head_name:
                cfg = dict(model_head.get_config())
                cfg["name"] = head_name
                dense = layers.Dense.from_config(cfg)
                result = dense(*args, **kwargs)
                dense.set_weights([_array(value) for value in model_head.weights])
                return result
            return layer(*args, **kwargs)

        # Match model.input's structure: a single-input model uses a bare tensor.
        collapsed = k.models.clone_model(source, input_tensors=inputs,
                                         call_function=call_function)
        for original in _body_layers(source):
            if original.name in folded or original.name == head_name:
                continue
            clone = _get_layer(collapsed, original.name)
            if clone is None:
                continue
            if original.weights:
                clone.set_weights([_array(value) for value in original.weights])
            if hasattr(clone, "finalize_state"):
                clone.finalize_state()
        return collapsed
