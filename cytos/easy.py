"""Convenience API for the common adaptation workflow.

The core API is intentionally explicit: :func:`cytos.adapt` takes an
:class:`~cytos.config.AdaptSpec`.  This module adds a shorter path for the common
case where you just want a validated memory setting and a working model.
"""

from __future__ import annotations

from typing import Any

from .config import AdaptSpec, MemorySpec
from .core import adapt, collapse

MEMORY_PRESETS: dict[str, dict[str, Any]] = {
    "gate": {"hidden": 16, "reg": "none"},
    "slot": {"slots": 8, "hidden": 16, "reg": "orth_entropy", "reg_weight": 1e-4},
    "prototype": {"slots": 8, "hidden": 16, "reg": "orth_entropy", "reg_weight": 1e-4},
    "ema": {"slots": 8, "hidden": 16, "reg": "orth_entropy", "reg_weight": 1e-4},
    "cross": {"hidden": 16, "reg": "orth_entropy", "reg_weight": 1e-4},
}


def make_memory(
    memory: str | dict[str, Any] | MemorySpec = "slot",
    **options: Any,
) -> MemorySpec:
    """Build a validated :class:`MemorySpec` from a name, dict, or spec.

    ``memory`` may be a preset name (``"gate"``, ``"slot"``, ``"prototype"``,
    ``"ema"``, ``"cross"``), a config dict, or an existing spec.  Keyword
    options override the preset values.  ``cross`` needs
    ``context_shape=(tokens, features)`` in ``options``.
    """
    if isinstance(memory, MemorySpec):
        return MemorySpec.from_dict({**memory.to_dict(), **options})

    options = dict(options)
    if isinstance(memory, dict):
        payload = dict(memory)
        payload.update(options)
        return MemorySpec.from_dict(payload)

    if "kind" in options:
        raise ValueError("pass the memory kind as the first argument, not kind=")
    kind = memory
    if kind not in MEMORY_PRESETS:
        raise ValueError(f"unknown memory preset {kind!r}; use {sorted(MEMORY_PRESETS)}")

    payload = dict(MEMORY_PRESETS[kind])
    payload.update(options)
    return MemorySpec(kind=kind, **payload)  # type: ignore[arg-type]


def make_spec(
    outputs: int,
    *,
    memory: str | dict[str, Any] | MemorySpec = "slot",
    target: Any = None,
    memory_options: dict[str, Any] | None = None,
    **options: Any,
) -> AdaptSpec:
    """Build a validated :class:`AdaptSpec` with sensible defaults.

    ``target=None`` adapts the last weighted layer.  Pass ``memory_options`` for
    memory-specific settings such as ``prototypes`` or ``context_shape``.  Any
    other keyword arguments are forwarded to :class:`AdaptSpec`.
    """
    spec_options = dict(options)
    mem = make_memory(memory, **(memory_options or {}))
    return AdaptSpec(outputs=outputs, target=target, memory=mem, **spec_options)


def quick_adapt(
    model: Any,
    outputs: int,
    *,
    memory: str | dict[str, Any] | MemorySpec = "slot",
    target: Any = None,
    memory_options: dict[str, Any] | None = None,
    **options: Any,
) -> Any:
    """Adapt ``model`` in one call.  Equivalent to ``adapt(model, make_spec(...))``."""
    spec = make_spec(
        outputs,
        memory=memory,
        target=target,
        memory_options=memory_options,
        **options,
    )
    return adapt(model, spec)


def quick_collapse(model: Any, base: Any, x: Any, *, fold: str = "exact") -> Any:
    """Fold an adapted model back into plain layers.  Thin alias for :func:`collapse`."""
    return collapse(model, base, x, fold=fold)


def list_memory_kinds() -> tuple[str, ...]:
    """Return the supported memory preset names."""
    return tuple(MEMORY_PRESETS)


__all__ = [
    "MEMORY_PRESETS",
    "list_memory_kinds",
    "make_memory",
    "make_spec",
    "quick_adapt",
    "quick_collapse",
]
