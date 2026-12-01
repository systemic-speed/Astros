"""Context-memory routers used by :class:`cytos.AstroMod`.

The router converts a context embedding into three modulation vectors:

* ``a`` -- input gate (optional),
* ``b`` -- output gate,
* ``s`` -- additive bias shift.

For bank-based routes the gates are stored in slots and retrieved with softmax
attention.  For the plain ``gate`` route they are read directly by small MLPs.
Cross-memory projects its tokens once and reuses that hidden representation for
both keys and values.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import keras as k
import numpy as np
from keras import layers, ops
from keras.saving import register_keras_serializable

from .config import MemorySpec


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _array(value: Any) -> np.ndarray:
    return np.asarray(ops.convert_to_numpy(value))


def _kmeans_plus_plus(points: np.ndarray, n_centers: int, seed: int = 0) -> np.ndarray:
    """Deterministic k-means++ initialisation using squared Euclidean distance."""
    points = np.asarray(points, dtype="float64")
    if points.ndim != 2 or len(points) == 0:
        raise ValueError("k-means++ needs a non-empty 2-D array")
    rng = np.random.default_rng(seed)
    centers = [points[rng.integers(len(points))]]
    for _ in range(1, n_centers):
        dist = np.min(((points[:, None, :] - np.asarray(centers)[None, :, :]) ** 2).sum(-1), axis=1)
        total = dist.sum()
        if total <= 1e-12:
            centers.append(points[rng.integers(len(points))])
        else:
            probs = dist / total
            centers.append(points[rng.choice(len(points), p=probs)])
    return np.asarray(centers, dtype="float32")


@register_keras_serializable(package="cytos")
class MemoryRouter(layers.Layer):
    """Retrieve context gates with one of five clean memory designs."""

    def __init__(self, spec: MemorySpec | dict[str, Any],
                 gate_dims: Sequence[int] = (0, 0, 0), gate_scale: float = 2.0,
                 **kwargs: Any):
        super().__init__(**kwargs)
        self.spec = MemorySpec.from_dict(spec)
        self.gate_dims = tuple(int(v) for v in gate_dims)
        self.gate_scale = float(gate_scale)
        if len(self.gate_dims) != 3:
            raise ValueError("gate_dims must be (a_dim, b_dim, s_dim)")
        self.total_dim = int(sum(self.gate_dims))
        if self.total_dim < 1:
            raise ValueError("at least one gate dimension is required")

    def build(self, input_shape: Any) -> None:
        if self.spec.kind == "cross":
            if not isinstance(input_shape, (list, tuple)) or len(input_shape) != 2:
                raise ValueError("cross memory expects [query, tokens] inputs")
            query_shape, token_shape = input_shape
        else:
            query_shape, token_shape = input_shape, None

        self.query = layers.Dense(self.spec.hidden, activation="relu", name="query")
        self.query.build(query_shape)

        if self.spec.kind == "gate":
            self._build_mlp_heads()
        elif self.spec.kind == "cross":
            self._build_cross(token_shape)
        else:
            self._build_bank()

        super().build(input_shape)

    def _build_mlp_heads(self) -> None:
        self.heads: list[layers.Dense | None] = []
        for index, dim in enumerate(self.gate_dims):
            if dim < 1:
                self.heads.append(None)
                continue
            head = layers.Dense(
                dim, kernel_initializer="zeros", bias_initializer="zeros",
                name=f"gate_head_{index}",
            )
            head.build((None, self.spec.hidden))
            self.heads.append(head)

    def _build_cross(self, token_shape: Any) -> None:
        # Project each view once, then reuse that hidden representation for both
        # attention keys and values.  Building the value head on the raw tokens
        # would make its parameter count scale with tokens * input_dim.
        self.token_down = layers.Dense(self.spec.hidden, activation="relu", name="token_down")
        self.token_down.build(token_shape)
        projected_shape = (None, token_shape[-2], self.spec.hidden)
        self.token_head = layers.Dense(
            self.total_dim, kernel_initializer="zeros", bias_initializer="zeros",
            name="token_values",
        )
        self.token_head.build(projected_shape)

    def _build_bank(self) -> None:
        if self.spec.kind == "prototype":
            context_dim = int(self.query.kernel.shape[0]) #type: ignore
            if self.spec.prototypes.shape[-1] != context_dim: #type: ignore
                raise ValueError(
                    f"prototypes have {self.spec.prototypes.shape[-1]} features but the " #type: ignore
                    f"context has {context_dim}; the context width depends on ctx "
                    "(ctx='input' is the simplest match for prototypes)")
            protos = ops.convert_to_tensor(self.spec.prototypes)
            projected = self.query(protos)
            keys = _kmeans_plus_plus(_array(projected), self.spec.slots)
            initializer = k.initializers.Constant(keys) #type: ignore
        else:
            initializer = k.initializers.GlorotUniform()

        self.keys = self.add_weight(
            shape=(self.spec.slots, self.spec.hidden), initializer=initializer,
            trainable=self.spec.kind != "ema", name="memory_keys",
        )

        if self.spec.noise:
            value_init = k.initializers.RandomNormal(stddev=self.spec.noise)
        else:
            value_init = "zeros"
        self.values = self.add_weight(
            shape=(self.spec.slots, self.total_dim), initializer=value_init,
            trainable=True, name="memory_values",
        )

    def _regularize_batched(self, keys: Any, weights: Any, training: bool) -> None:
        """Regularize per-example token keys for cross-attention."""
        if not training or self.spec.reg_weight <= 0 or self.spec.reg == "none":
            return
        keys = ops.cast(keys, "float32")
        weights = ops.cast(weights, "float32")
        n = ops.shape(keys)[-2] #type: ignore
        eye = ops.cast(ops.eye(n), "float32")
        gram = ops.matmul(keys, ops.transpose(keys, (0, 2, 1)))
        if self.spec.reg in ("orth", "orth_entropy"):
            self.add_loss(self.spec.reg_weight * ops.mean((gram - eye) ** 2)) #type: ignore
        if self.spec.reg == "orth_entropy":
            usage = ops.mean(weights, axis=0)
            entropy = -ops.sum(usage * ops.log(usage + 1e-8)) #type: ignore
            self.add_loss(-self.spec.reg_weight * entropy)
        if self.spec.reg == "contrast":
            norm = ops.sqrt(ops.sum(keys ** 2, axis=-1, keepdims=True) + 1e-8) #type: ignore
            unit = keys / norm
            sim = ops.matmul(unit, ops.transpose(unit, (0, 2, 1)))
            mask = ops.cast(1.0 - eye, "float32") #type: ignore
            off = sim * mask #type: ignore
            shifted = off - ops.max(off, axis=-1, keepdims=True) #type: ignore
            denom = ops.sum(ops.exp(shifted) * mask, axis=-1, keepdims=True) + 1e-8 #type: ignore
            positive = ops.sum(sim * eye, axis=-1, keepdims=True) #type: ignore
            self.add_loss(self.spec.reg_weight * ops.mean(ops.log(denom) - positive)) #type: ignore

    def _regularize(self, keys: Any, weights: Any, training: bool) -> None:
        if not training or self.spec.reg_weight <= 0 or self.spec.reg == "none":
            return
        keys = ops.cast(keys, "float32")
        weights = ops.cast(weights, "float32")
        gram = ops.matmul(keys, ops.transpose(keys))
        eye = ops.cast(ops.eye(ops.shape(keys)[0]), "float32") #type: ignore
        if self.spec.reg in ("orth", "orth_entropy"):
            self.add_loss(self.spec.reg_weight * ops.mean((gram - eye) ** 2)) #type: ignore
        if self.spec.reg == "orth_entropy":
            usage = ops.mean(weights, axis=0)
            entropy = -ops.sum(usage * ops.log(usage + 1e-8)) #type: ignore
            self.add_loss(-self.spec.reg_weight * entropy)
        if self.spec.reg == "contrast":
            norm = ops.sqrt(ops.sum(keys ** 2, axis=-1, keepdims=True) + 1e-8) #type: ignore
            unit = keys / norm
            sim = ops.matmul(unit, ops.transpose(unit))
            n = ops.shape(sim)[0] #type: ignore
            mask = ops.cast(1.0 - ops.eye(n), "float32")
            off = sim * mask #type: ignore
            off_exp = ops.exp(off - ops.max(off, axis=-1, keepdims=True))
            denom = ops.sum(off_exp * mask, axis=-1, keepdims=True) + 1e-8 #type: ignore
            positive = ops.sum(sim * eye, axis=-1, keepdims=True) #type: ignore
            loss = ops.mean(ops.log(denom) - positive) #type: ignore
            self.add_loss(self.spec.reg_weight * loss) #type: ignore

    def _split(self, values: Any) -> tuple[Any | None, Any | None, Any | None]:
        outputs: list[Any | None] = []
        offset = 0
        for index, dim in enumerate(self.gate_dims):
            if dim < 1:
                outputs.append(None)
                continue
            part = values[..., offset:offset + dim]
            offset += dim
            outputs.append(self.gate_scale * ops.sigmoid(part) if index < 2 else part) #type: ignore
        return outputs[0], outputs[1], outputs[2]

    def attention(self, inputs: Any) -> Any:
        """Return retrieval weights without applying gates or regularizers."""
        if not self.built:
            raise RuntimeError("router must be built before asking for attention")
        if self.spec.kind == "cross":
            query_input, token_input = inputs
            query = self.query(query_input)
            token_keys = self.token_down(token_input)
            scale = math.sqrt(self.spec.hidden) * self.spec.temperature
            logits = ops.matmul(query[:, None, :], ops.transpose(token_keys, (0, 2, 1))) / scale #type: ignore
            return ops.softmax(logits, axis=-1)
        query = self.query(inputs)
        scale = math.sqrt(self.spec.hidden) * self.spec.temperature
        logits = ops.matmul(query, ops.transpose(self.keys)) / scale #type: ignore
        return ops.softmax(logits, axis=-1)

    def call(self, inputs: Any, training: bool | None = None) -> tuple[Any | None, ...]:
        training = bool(training)
        if self.spec.kind == "cross":
            query_input, token_input = inputs
            query = self.query(query_input)
            token_keys = self.token_down(token_input)
            scale = math.sqrt(self.spec.hidden) * self.spec.temperature
            logits = ops.matmul(query[:, None, :], ops.transpose(token_keys, (0, 2, 1))) / scale #type: ignore
            weights = ops.softmax(logits, axis=-1)
            raw = self.token_head(token_keys)
            mixed = ops.squeeze(ops.matmul(weights, raw), axis=1)
            self._regularize_batched(token_keys, weights, training)
            return self._split(mixed)

        query = self.query(inputs)
        if self.spec.kind == "gate":
            parts: list[Any | None] = []
            for index, (head, dim) in enumerate(zip(self.heads, self.gate_dims)):
                if head is None or dim < 1:
                    parts.append(None)
                else:
                    value = head(query)
                    parts.append(self.gate_scale * ops.sigmoid(value) if index < 2 else value) #type: ignore
            return tuple(parts)

        if self.spec.kind == "ema" and training:
            batch_mean = ops.mean(query, axis=0)
            decay = ops.cast(self.spec.ema_decay, query.dtype)
            self.keys.assign(decay * self.keys + (1.0 - decay) * batch_mean) #type: ignore

        scale = math.sqrt(self.spec.hidden) * self.spec.temperature
        logits = ops.matmul(query, ops.transpose(self.keys)) / scale #type: ignore
        weights = ops.softmax(logits, axis=-1)
        mixed = ops.matmul(weights, self.values)
        self._regularize(self.keys, weights, training)
        return self._split(mixed)

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update(spec=self.spec.to_dict(), gate_dims=list(self.gate_dims),
                      gate_scale=self.gate_scale)
        return config

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "MemoryRouter":
        payload = dict(config)
        if isinstance(payload.get("spec"), dict):
            payload["spec"] = MemorySpec.from_dict(payload["spec"])
        return cls(**payload)
