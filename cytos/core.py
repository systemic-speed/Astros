"""Core Keras adapter: insert gated layers and fold them back into plain layers."""

from __future__ import annotations

import math
from typing import Any, Literal, Sequence

import keras as k
import numpy as np
from keras import layers, ops
from keras.saving import register_keras_serializable

from .config import AdaptSpec, Task
from .memory import MemoryRouter

SUPPORTED = {"Dense", "EinsumDense", "Conv1D", "Conv2D", "Conv3D"}
Fold = Literal["exact", "average"]


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def _array(value: Any) -> np.ndarray:
    return np.asarray(ops.convert_to_numpy(value))


def _reduce_gate(value: Any, fold: Fold) -> np.ndarray:
    array = np.asarray(ops.convert_to_numpy(ops.cast(value, "float32")))
    return array[0] if fold == "exact" else array.mean(axis=0)


def _loss_metrics(task: Task) -> tuple[Any, list[Any]]:
    if task == "classification":
        return (k.losses.SparseCategoricalCrossentropy(from_logits=True),
                [k.metrics.SparseCategoricalAccuracy(name="accuracy")])
    if task == "regression":
        return k.losses.MeanSquaredError(), [k.metrics.MeanAbsoluteError(name="mae")]
    if task == "multilabel":
        return (k.losses.BinaryCrossentropy(from_logits=True),
                [k.metrics.BinaryAccuracy(name="accuracy")])
    raise ValueError(f"unknown task {task!r}")


def pool(tensor: Any, mode: Literal["mean", "meanmax"] = "mean") -> Any:
    """Reduce spatial/temporal axes to a per-channel summary."""
    rank = len(tensor.shape)
    if rank <= 2:
        return tensor
    axes = list(range(1, rank - 1))
    mean = ops.mean(tensor, axis=axes)
    if mode == "mean":
        return mean
    if mode == "meanmax":
        return ops.concatenate([mean, ops.max(tensor, axis=axes)], axis=-1)
    raise ValueError(f"unknown pooling mode {mode!r}")


def grid(tensor: Any, size: int = 8) -> Any:
    """Coarsen spatial axes into a flat grid context."""
    rank = len(tensor.shape)
    if rank <= 2:
        return tensor
    spatial = tensor.shape[1:-1]
    if any(dim is None for dim in spatial) or size < 1:
        return pool(tensor)
    pool_size = [max(1, math.ceil(int(dim) / size)) for dim in spatial]
    pooling = {3: layers.AveragePooling1D, 4: layers.AveragePooling2D, 5: layers.AveragePooling3D}

    if rank not in pooling:
        return pool(tensor)
    coarsened = pooling[rank](pool_size[0], padding="same")(tensor)
    return layers.Flatten()(coarsened)


def lift(gate: Any, rank: int) -> Any:
    """Broadcast a ``(batch, features)`` gate to ``rank`` dimensions."""
    for _ in range(max(0, rank - 2)):
        gate = ops.expand_dims(gate, 1)
    return gate


def _context(mode: str, inputs: Any, previous: Any, spec: AdaptSpec) -> Any:
    if mode == "input":
        return pool(inputs, spec.pool_mode)
    if mode == "prev":
        return pool(previous, spec.pool_mode)
    if mode == "both":
        return ops.concatenate([pool(inputs, spec.pool_mode),
                                pool(previous, spec.pool_mode)], axis=-1)
    if mode == "grid":
        return grid(inputs, spec.grid_size)
    if mode == "all":
        return ops.concatenate([grid(inputs, spec.grid_size),
                                pool(previous, spec.pool_mode)], axis=-1)
    raise ValueError(f"unknown context {mode!r}")


def _functional(model: k.Model) -> k.Model:
    if not isinstance(model, k.Model):
        raise TypeError("expected a keras.Model instance")
    if not getattr(model, "inputs", None) or not getattr(model, "outputs", None):
        raise ValueError("subclassed models are not supported")
    if isinstance(model, k.Sequential):
        return k.Model(inputs=model.inputs[0], outputs=model.outputs)
    return model


def _body_layers(model: k.Model) -> list[layers.Layer]:
    return [layer for layer in model.layers if not isinstance(layer, layers.InputLayer)]


def _output_head(model: k.Model) -> layers.Dense:
    weighted = [layer for layer in _body_layers(model) if layer.weights]
    heads = [layer for layer in reversed(weighted) if isinstance(layer, layers.Dense)]
    if not heads:
        raise ValueError("model must end in a Dense (logits) layer")
    return heads[0]


def _kernel_bias(layer: layers.Layer) -> tuple[np.ndarray, np.ndarray | None]:
    weights = [_array(value) for value in layer.weights]
    if len(weights) == 1:
        return weights[0], None
    if len(weights) == 2:
        return weights[0], weights[1]
    raise ValueError(f"cannot adapt {layer.name}: expected kernel and optional bias")


def _activation_name(layer: layers.Layer) -> Any:
    return layer.get_config().get("activation", "linear")


def _copy_dense_weights(source: layers.Dense, target: layers.Dense) -> None:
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
            raise TypeError("target must be None, an int, a name, or a list of them")
        if layer not in selected:
            selected.append(layer)
    if not selected:
        raise ValueError("no layers selected")
    return selected


@register_keras_serializable(package="cytos")
class ConstScale(layers.Layer):
    """Multiply the last axis by a fixed vector (used when collapsing)."""

    def __init__(self, scale: Sequence[float], **kwargs: Any):
        super().__init__(**kwargs)
        self.scale = np.asarray(scale, dtype="float32")

    def call(self, inputs: Any) -> Any:
        return inputs * ops.cast(ops.convert_to_tensor(self.scale), inputs.dtype)

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update(scale=self.scale.tolist())
        return config


@register_keras_serializable(package="cytos")
class AstroMod(layers.Layer):
    """A frozen linear layer wrapped with context-gated modulation.

    The wrapped layer starts as an exact copy of the original.  Every gate is the
    identity matrix at initialisation, so an untrained adapter matches the base model.
    ``collapse()`` folds the learned gates back into ordinary layers.
    """

    def __init__(self, *, layer_kind: str, layer_config: dict[str, Any],
                 spec: AdaptSpec | dict[str, Any], kernel: np.ndarray | None = None,
                 bias: np.ndarray | None = None, target_name: str | None = None,
                 target_index: int | None = None, **kwargs: Any):
        
        super().__init__(**kwargs)

        if layer_kind not in SUPPORTED:
            raise ValueError(f"unsupported layer kind {layer_kind!r}; use {sorted(SUPPORTED)}")
        
        self.kind = layer_kind
        self.cfg = dict(layer_config)
        self.spec = AdaptSpec.from_dict(spec)
        self.units = self.cfg.get("units", self.cfg.get("filters"))
        
        if self.units is None:
            raise ValueError("layer config needs units or filters")
        
        self.act = k.activations.get(self.cfg.get("activation") or "linear")
        self._kernel = None if kernel is None else np.asarray(kernel)
        self._bias = None if bias is None else np.asarray(bias)
        self.target_name = target_name
        self.target_index = target_index
        self.n = 0
        self.domain = self.spec.domain

    def build(self, input_shape: Any) -> None:
        shapes = list(input_shape) if isinstance(input_shape, (list, tuple)) else [input_shape]
        cross = self.spec.memory.kind == "cross"
        expected = 3 if cross else 2
        if len(shapes) != expected:
            raise ValueError(f"{self.name} expects {expected} inputs, got {len(shapes)}")
        xs, query_shape = shapes[0], shapes[1]
        token_shape = shapes[2] if cross else None
        if xs[-1] is None or query_shape[-1] is None:
            raise ValueError("AstroMod needs known last dimensions")
        if self.cfg.get("data_format", "channels_last") != "channels_last":
            raise ValueError("only channels_last convolutions are supported")

        cfg = {key: value for key, value in self.cfg.items() if key != "name"}
        cfg.update(activation="linear", use_bias=False)
        self.lin = getattr(layers, self.kind).from_config(cfg)
        self.lin.build(xs)
        self.lin.trainable = self.spec.train_base

        self.B = self.add_weight(shape=(self.units,), initializer="zeros",
                                 trainable=False, name="B")
        if self._bias is not None:
            self.B.assign(np.asarray(self._bias))
        if self._kernel is not None:
            self.lin.kernel.assign(np.asarray(self._kernel))

        grouped = self.kind.startswith("Conv") and self.cfg.get("groups", 1) > 1
        if grouped and (self.spec.sides == "ab" or self.spec.demod):
            raise ValueError("input gates/demod are not supported for grouped convolutions")

        self.n = int(xs[-1])
        self.two_side = self.spec.sides == "ab" or self.spec.demod
        self.one_side = not self.spec.demod
        nb = (self.units + self.domain - 1) // self.domain #type: ignore
        na = (self.n + self.domain - 1) // self.domain
        a_dim = na if self.two_side else 0
        b_dim = nb if self.one_side else 0
        s_dim = self.units if self.spec.side else 0

        router_inputs = [query_shape, token_shape] if cross else query_shape
        self.router = MemoryRouter(self.spec.memory, (a_dim, b_dim, s_dim), #type: ignore
                                   gate_scale=self.spec.gate_scale, name="router")
        self.router.build(router_inputs)

        if self.spec.demod and _array(self.lin.kernel).shape[-2] != self.n:
            raise ValueError("demod kernel input dimension does not match the gate size")
        super().build(input_shape)

    def spread(self, gate: Any, size: int) -> Any:
        if self.domain == 1:
            return gate
        return ops.repeat(gate, self.domain, axis=-1)[..., :size] #type: ignore

    def _apply_demod(self, a: Any) -> Any:
        sq = self.lin.kernel ** 2
        if len(sq.shape) > 2:
            sq = ops.sum(sq, axis=tuple(range(len(sq.shape) - 2)))
        sq = ops.cast(sq, "float32")
        a = ops.cast(a, "float32")
        norm = ops.sqrt(ops.sum(sq, axis=0) + 1e-8) #type: ignore
        return norm / ops.sqrt(ops.matmul(a * a, sq) + 1e-8) #type: ignore

    def call(self, inputs: Any, training: bool | None = None) -> Any:
        tensors = list(inputs) if isinstance(inputs, (list, tuple)) else [inputs]
        x = tensors[0]
        ctx = tensors[1:] if self.spec.memory.kind == "cross" else tensors[1]
        a, b, shift = self.router(ctx, training=training)
        rank = len(x.shape)

        if self.spec.reg:
            terms = [ops.mean((gate - 1.0) ** 2)
                     for gate in (a, b) if gate is not None]
            if terms:
                self.add_loss(self.spec.reg * sum(terms)) #type: ignore

        if a is not None:
            a = self.spread(a, self.n)
            x = x * lift(a, rank)
        if self.spec.demod:
            b = self._apply_demod(a)
        z = self.lin(x)
        if b is not None:
            b = self.spread(b, self.units) #type: ignore
            if self.spec.where == "weights":
                z = z * lift(b, rank)
        z = z + self.B + (0.0 if shift is None else lift(shift, rank))
        z = self.act(z)
        if b is not None and self.spec.where == "outputs":
            z = z * lift(b, rank)
        return z

    def gates(self, ctx: Any, fold: Fold = "exact") -> tuple[np.ndarray | None, ...]:
        """Return averaged or first-row gates for collapse."""
        a, b, shift = self.router(ctx, training=False)
        if self.spec.demod:
            b = self._apply_demod(a)
        arrays: list[np.ndarray | None] = []
        for value, size in ((a, self.n), (b, self.units), (shift, self.units)):
            if value is None:
                arrays.append(None)
                continue
            if size and ops.shape(value)[-1] != size: #type: ignore
                value = self.spread(value, size)
            arrays.append(_reduce_gate(value, fold))
        return arrays[0], arrays[1], arrays[2]

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update(layer_kind=self.kind, layer_config=self.cfg,
                      spec=self.spec.to_dict(), target_name=self.target_name,
                      target_index=self.target_index)
        return config

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "AstroMod":
        payload = dict(config)
        if isinstance(payload.get("spec"), dict):
            payload["spec"] = AdaptSpec.from_dict(payload["spec"])
        return cls(**payload)


def _compiled(model: k.Model, spec: AdaptSpec) -> k.Model:
    loss, metrics = _loss_metrics(spec.task)
    model.compile(optimizer=k.optimizers.Adam(spec.lr), loss=loss, metrics=metrics)
    return model


def adapt(model: k.Model, spec: AdaptSpec | dict[str, Any]) -> k.Model:
    """Freeze ``model`` and insert :class:`AstroMod` layers at ``spec.target``."""
    spec = AdaptSpec.from_dict(spec)
    source = _functional(model)
    if len(source.inputs) != 1 or len(source.outputs) != 1:
        raise ValueError("adapt supports single-input, single-output models")

    cross = spec.memory.kind == "cross"
    source_shape = tuple(source.inputs[0].shape[1:])

    if cross:
        if len(source_shape) != 1 or source_shape[0] is None:
            raise ValueError("cross memory needs a flat main input")
        
        if len(spec.memory.context_shape) != 2 or any(dim is None for dim in spec.memory.context_shape): #type: ignore
            raise ValueError("cross memory context_shape must be (tokens, features)")
        
        main_dim = int(source_shape[0])
        token_dim = int(np.prod(spec.memory.context_shape)) #type: ignore
        model_inputs = k.Input(shape=(main_dim + token_dim,), name="main_and_context") #type: ignore
        main_input = model_inputs[:, :main_dim] #type: ignore
        external = layers.Reshape(spec.memory.context_shape)(model_inputs[:, main_dim:]) #type: ignore
    else:
        main_input = k.Input(shape=source_shape)
        external = None
        model_inputs = main_input

    body = _body_layers(source)
    head = _output_head(source)
    body = body[:body.index(head)]
    targets = _resolve_targets(body, spec.target)
    target_names = {layer.name for layer in targets}
    head_name = head.name
    originals = {layer.name: layer for layer in targets}
    astro: dict[str, AstroMod] = {}
    new_head: list[layers.Dense | None] = [None]

    def clone_function(layer: layers.Layer) -> layers.Layer:
        return layer.__class__.from_config(layer.get_config())

    def call_function(layer: layers.Layer, *args: Any, **kwargs: Any) -> Any:
        if isinstance(layer, layers.InputLayer):
            return layer(*args, **kwargs)
        name = layer.name
        if name in target_names:
            previous = args[0]
            if isinstance(previous, (list, tuple)):
                raise ValueError("multi-input layers cannot be adapted")
            query_ctx = _context(spec.ctx, main_input, previous, spec)
            if name not in astro:
                original = originals[name]
                kernel, bias = _kernel_bias(original)
                astro[name] = AstroMod(
                    layer_kind=original.__class__.__name__,
                    layer_config=original.get_config(),
                    spec=spec, kernel=kernel, bias=bias, target_name=name,
                    target_index=source.layers.index(original),
                )
            ctx_inputs = [previous, query_ctx, external] if cross else [previous, query_ctx]
            return astro[name](ctx_inputs)
        if name == head_name:
            dense = layers.Dense(spec.outputs, activation=_activation_name(head),
                                 name=head_name + "_adapted")
            result = dense(*args, **kwargs)
            _copy_dense_weights(head, dense)
            new_head[0] = dense
            return result
        return layer(*args, **kwargs)

    if cross:
        # clone_model insists that input_tensors match model.input's structure,
        # so rebuild the Functional graph directly with the combined input.
        output_tensors = source._run_through_graph(
            main_input, operation_fn=clone_function, call_fn=call_function)
        adapted = k.Model(inputs=model_inputs, outputs=output_tensors)
    else:
        adapted = k.models.clone_model(source, input_tensors=main_input,
                                       clone_function=clone_function,
                                       call_function=call_function)
    if new_head[0] is None:
        raise ValueError("the output head was not reached")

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

    adapted._astro_spec = spec.to_dict()  # type: ignore[attr-defined]
    adapted._astro_head_name = head_name  # type: ignore[attr-defined]
    adapted._astro_target_names = sorted(target_names)  # type: ignore[attr-defined]
    return _compiled(adapted, spec)


def _context_arrays(model: k.Model, x: Any, batch_size: int) -> tuple[list[Any], list[int]]:
    astro_layers = [layer for layer in model.layers if isinstance(layer, AstroMod)]
    if not astro_layers:
        raise ValueError("no AstroMod layers found")
    outputs: list[Any] = []
    counts: list[int] = []
    for layer in astro_layers:
        ctx = layer.input[1:]
        if not isinstance(ctx, (list, tuple)):
            ctx = [ctx]
        outputs.extend(ctx)
        counts.append(len(ctx))
    predicted = k.Model(inputs=model.inputs, outputs=outputs).predict(
        x, batch_size=batch_size, verbose='0')
    values = list(predicted) if len(outputs) > 1 else [predicted]
    if len(values) != len(outputs):
        raise ValueError("unexpected context output structure")
    return values, counts


def _slice_contexts(values: list[Any], counts: list[int]) -> list[Any]:
    result: list[Any] = []
    offset = 0
    for count in counts:
        part = values[offset:offset + count]
        result.append(part[0] if count == 1 else part)
        offset += count
    return result


def collapse(model: k.Model, pre: k.Model, x: Any, *, fold: Fold = "exact",
             inplace: bool = False, batch_size: int = 32) -> k.Model:
    """Fold gates into ordinary layers.

    ``fold='exact'`` uses the first calibration sample, which is exact for a
    per-example gate.  ``fold='average'`` averages gates across the calibration
    set.  Output gates applied after the activation are kept as fixed scale
    layers, per the clean collapse policy.
    """
    if fold not in ("exact", "average"):
        raise ValueError("fold must be 'exact' or 'average'")
    source = _functional(pre)
    astro_layers = [layer for layer in model.layers if isinstance(layer, AstroMod)]
    if not astro_layers:
        raise ValueError("no AstroMod layers found")

    pre_head = _output_head(source)
    head_name = getattr(model, "_astro_head_name", pre_head.name)
    model_head = _output_head(model)
    contexts, counts = _context_arrays(model, x, batch_size)
    layer_contexts = _slice_contexts(contexts, counts)

    folded: dict[str, tuple[np.ndarray, np.ndarray | None, np.ndarray | None, bool]] = {}
    structural = model_head.units != pre_head.units
    source_names = {layer.name for layer in _body_layers(source)}

    for layer, ctx in zip(astro_layers, layer_contexts):
        name = layer.target_name
        if name is None or name not in source_names:
            raise ValueError("cannot map an AstroMod layer back to the source model")
        a, b, shift = layer.gates(ctx, fold)
        kernel = _array(layer.lin.kernel).copy()
        bias = _array(layer.B).copy()
        if a is not None:
            kernel = kernel * a.reshape([1] * (kernel.ndim - 2) + [-1, 1])
        post_scale = None
        if b is not None:
            if layer.spec.where == "outputs":
                post_scale = b
                structural = True
            else:
                kernel = kernel * b.reshape([1] * (kernel.ndim - 1) + [-1])
        if shift is not None:
            bias = bias + shift
        has_bias = bool(layer.cfg.get("use_bias", True))
        force_bias = not has_bias and shift is not None
        if force_bias:
            structural = True
        folded[name] = (kernel, None if not has_bias and not force_bias else bias,
                        post_scale, force_bias)

    if inplace and not structural:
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
    return _compiled(collapsed, _astro_spec(model))


def _astro_spec(model: k.Model) -> AdaptSpec:
    raw = getattr(model, "_astro_spec", None)
    if raw is None:
        layer = next((l for l in model.layers if isinstance(l, AstroMod)), None)
        if layer is None:
            raise ValueError("model has no adaptation config")
        return layer.spec
    return AdaptSpec.from_dict(raw)


def routing(model: k.Model, x: Any, batch_size: int = 256, index: int = 0) -> np.ndarray:
    """Retrieval weights ``(len(x), slots_or_tokens)`` of the ``index``-th memory router.

    Routers are counted in model order and ``gate`` adapters are skipped.
    """
    astro = [l for l in model.layers if isinstance(l, AstroMod)]
    memory = [l for l in astro if l.spec.memory.kind != "gate"]
    if not memory:
        raise ValueError("no memory router found in the model")
    if not 0 <= index < len(memory):
        raise ValueError(f"index {index} out of range for {len(memory)} memory routers")
    layer = memory[index]
    values, counts = _context_arrays(model, x, batch_size)
    ctx = _slice_contexts(values, counts)[astro.index(layer)]
    return _array(layer.router.attention(ctx))


def collapse_slots(model: k.Model, pre: k.Model, x: Any, *, batch_size: int = 32,
                   index: int = 0):
    """Hard-routing collapse: one plain model per top-routed memory slot."""
    top = routing(model, x, batch_size, index).argmax(-1)
    models = {int(slot): collapse(model, pre, x[top == slot], batch_size=batch_size)
              for slot in np.unique(top) if np.any(top == slot)}
    if not models:
        raise ValueError("no routed samples")
    fallback = models[int(np.bincount(top).argmax())]

    def predict(x_new: Any) -> np.ndarray:
        slots = routing(model, x_new, batch_size, index).argmax(-1)
        out = None
        for slot in np.unique(slots):
            rows = slots == slot
            part = models.get(int(slot), fallback).predict(
                x_new[rows], batch_size=batch_size, verbose='0')
            if out is None:
                out = np.zeros((len(x_new), part.shape[-1]), part.dtype)
            out[rows] = part
        return out if out is not None else np.empty((0,))

    return models, predict
