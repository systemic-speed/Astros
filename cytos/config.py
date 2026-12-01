"""Clean, serializable configuration objects for cytos adapters."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Literal, Sequence

import numpy as np

MemoryKind = Literal["gate", "slot", "prototype", "ema", "cross"]
MemoryReg = Literal["none", "orth", "orth_entropy", "contrast"]
ContextMode = Literal["input", "prev", "both", "grid", "all"]
Task = Literal["classification", "regression", "multilabel"]
Where = Literal["weights", "outputs"]
Sides = Literal["b", "ab"]
PoolMode = Literal["mean", "meanmax"]

MEMORY_KINDS: tuple[str, ...] = ("gate", "slot", "prototype", "ema", "cross")
MEMORY_REGS: tuple[str, ...] = ("none", "orth", "orth_entropy", "contrast")
CONTEXT_MODES: tuple[str, ...] = ("input", "prev", "both", "grid", "all")
TASKS: tuple[str, ...] = ("classification", "regression", "multilabel")
WHERE_MODES: tuple[str, ...] = ("weights", "outputs")
SIDES: tuple[str, ...] = ("b", "ab")
POOL_MODES: tuple[str, ...] = ("mean", "meanmax")


@dataclass(frozen=True)
class MemorySpec:
    """How an adapter retrieves context-conditioned gates.

    ``kind`` choices:

    * ``gate`` -- plain MLP gate, no memory bank.
    * ``slot`` -- softmax attention over learned random keys.
    * ``prototype`` -- softmax attention over keys initialised from data prototypes.
    * ``ema`` -- attention over a running EMA bank of context embeddings.
    * ``cross`` -- query attends to an explicit external context tensor (e.g. views).

    ``reg`` choices are ``none``, ``orth``, ``orth_entropy`` and ``contrast``.
    """

    kind: MemoryKind = "slot"
    slots: int = 4
    hidden: int = 16
    reg: MemoryReg = "orth_entropy"
    reg_weight: float = 1e-4
    noise: float = 0.0
    temperature: float = 1.0
    ema_decay: float = 0.9
    prototypes: np.ndarray | None = None
    context_shape: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.kind not in MEMORY_KINDS:
            raise ValueError(f"unknown memory kind {self.kind!r}; use {MEMORY_KINDS}")
        if self.reg not in MEMORY_REGS:
            raise ValueError(f"unknown memory regularizer {self.reg!r}; use {MEMORY_REGS}")
        if self.hidden < 1:
            raise ValueError("hidden must be a positive integer")
        if self.kind != "gate" and self.slots < 1:
            raise ValueError("slots must be a positive integer for memory banks")
        if self.reg_weight < 0:
            raise ValueError("reg_weight must be non-negative")
        if self.noise < 0:
            raise ValueError("noise must be non-negative")
        if self.temperature <= 0:
            raise ValueError("temperature must be positive")
        if not 0.0 <= self.ema_decay < 1.0:
            raise ValueError("ema_decay must be in [0, 1)")
        if self.kind == "cross" and self.context_shape is None:
            raise ValueError("cross memory requires context_shape")
        if self.kind == "prototype":
            if self.prototypes is None:
                raise ValueError("prototype memory needs prototypes=... (e.g. class means)")
            prototypes = np.asarray(self.prototypes)
            if prototypes.ndim != 2:
                raise ValueError("prototypes must be a 2-D array")
            object.__setattr__(self, "prototypes", prototypes.astype("float32"))
        if self.context_shape is not None:
            object.__setattr__(self, "context_shape", tuple(int(v) for v in self.context_shape))

    def __eq__(self, other: object) -> bool:
        # Compare dicts so ndarray prototypes don't make `==` ambiguous.
        if not isinstance(other, MemorySpec):
            return NotImplemented
        return self.to_dict() == other.to_dict()

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dictionary."""
        return {
            "kind": self.kind,
            "slots": self.slots,
            "hidden": self.hidden,
            "reg": self.reg,
            "reg_weight": float(self.reg_weight),
            "noise": float(self.noise),
            "temperature": float(self.temperature),
            "ema_decay": float(self.ema_decay),
            "prototypes": None if self.prototypes is None else np.asarray(self.prototypes).tolist(),
            "context_shape": None if self.context_shape is None else list(self.context_shape),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | "MemorySpec") -> "MemorySpec":
        if isinstance(data, cls):
            return data
        payload = dict(data) #type: ignore
        if payload.get("prototypes") is not None: #type: ignore
            payload["prototypes"] = np.asarray(payload["prototypes"], dtype="float32") #type: ignore

        if payload.get("context_shape") is not None: #type: ignore
            payload["context_shape"] = tuple(payload["context_shape"]) #type: ignore

        return cls(**payload) #type: ignore

    def with_(self, **changes: Any) -> "MemorySpec":
        """Return a copy with selected fields replaced."""
        return replace(self, **changes)


@dataclass(frozen=True)
class AdaptSpec:
    """Full specification for :func:`cytos.adapt`."""

    outputs: int
    task: Task = "classification"
    target: str | int | Sequence[str | int] | None = None
    ctx: ContextMode = "both"
    pool_mode: PoolMode = "meanmax"
    grid_size: int = 8
    domain: int = 1
    reg: float = 0.0
    where: Where = "weights"
    sides: Sides = "ab"
    gate_scale: float = 2.0
    side: bool = False
    demod: bool = False
    train_base: bool = False
    lr: float = 1e-3
    memory: MemorySpec = field(default_factory=MemorySpec)

    def __post_init__(self) -> None:
        if self.outputs < 1:
            raise ValueError("outputs must be a positive integer")
        if self.task not in TASKS:
            raise ValueError(f"unknown task {self.task!r}; use {TASKS}")
        if self.ctx not in CONTEXT_MODES:
            raise ValueError(f"unknown context {self.ctx!r}; use {CONTEXT_MODES}")
        if self.pool_mode not in POOL_MODES:
            raise ValueError(f"unknown pool_mode {self.pool_mode!r}; use {POOL_MODES}")
        if self.grid_size < 1:
            raise ValueError("grid_size must be a positive integer")
        if self.domain < 1:
            raise ValueError("domain must be a positive integer")
        if self.where not in WHERE_MODES:
            raise ValueError(f"unknown where {self.where!r}; use {WHERE_MODES}")
        if self.sides not in SIDES:
            raise ValueError(f"unknown sides {self.sides!r}; use {SIDES}")
        if self.reg < 0:
            raise ValueError("reg must be non-negative")
        if self.lr <= 0:
            raise ValueError("lr must be positive")
        if self.demod and self.where != "weights":
            raise ValueError("demod requires where='weights'")
        object.__setattr__(self, "memory", MemorySpec.from_dict(self.memory))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dictionary."""
        target = self.target
        if isinstance(target, (list, tuple)):
            target = list(target)
        return {
            "outputs": self.outputs,
            "task": self.task,
            "target": target,
            "ctx": self.ctx,
            "pool_mode": self.pool_mode,
            "grid_size": self.grid_size,
            "domain": self.domain,
            "reg": float(self.reg),
            "where": self.where,
            "sides": self.sides,
            "gate_scale": float(self.gate_scale),
            "side": bool(self.side),
            "demod": bool(self.demod),
            "train_base": bool(self.train_base),
            "lr": float(self.lr),
            "memory": self.memory.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any] | "AdaptSpec") -> "AdaptSpec":
        if isinstance(data, cls):
            return data
        payload = dict(data) #type: ignore
        payload["memory"] = MemorySpec.from_dict(payload.get("memory", {})) #type: ignore
        return cls(**payload) #type: ignore

    def with_(self, **changes: Any) -> "AdaptSpec":
        """Return a copy with selected fields replaced."""
        return replace(self, **changes)
