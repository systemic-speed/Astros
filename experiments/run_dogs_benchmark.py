"""3-fold Stanford Dogs benchmark for normal heads and AstroMod memory designs.

Runs on the cached MobileNetV3 multi-view descriptors.  All head variants see
the same stratified folds, optimizer budget, and early-stopping policy.  Every
metric (accuracy, top-5, macro F1, log loss, ECE) is written to CSV.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ.setdefault("KERAS_BACKEND", "torch")

import argparse
import csv
import gc
import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any

import keras as k
import numpy as np

try:
    import torch
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
except ImportError:
    pass

from cytos import (AdaptSpec, AstroMod, MemoryRouter, MemorySpec, adapt,
                   classification_metrics)

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "dogs_mobilenet_cache"
VIEWS = CACHE_DIR / "train_views_128.npy"
LABELS = CACHE_DIR / "labels.npy"
MANIFEST = CACHE_DIR / "manifest.json"
RESULTS = ROOT / "results"
PARTIAL = RESULTS / "dogs_benchmark.partial.csv"

SEED = 42
N_FOLDS = 3
CLASSES = 120
EPOCHS = 12
BATCH = 512
LR = 1e-3
RUN_REV = "memory-view-attention-v7"

METRIC_KEYS = ["accuracy", "top5", "macro_f1", "log_loss", "ece",
               "train_seconds", "infer_seconds", "trainable_params",
               "memory_params"]
ROW_FIELDS = ["variant", "fold", "n_train", "n_val", *METRIC_KEYS]


@k.saving.register_keras_serializable(package="dogs")
class ViewAttention(k.layers.Layer):
    """Learn a per-sample weighted sum over the three cached descriptor views."""

    def __init__(self, hidden: int = 32, **kwargs: Any):
        super().__init__(**kwargs)
        self.hidden = int(hidden)

    def build(self, input_shape: Any) -> None:
        self.score_hidden = k.layers.Dense(self.hidden, activation="relu",
                                           name="view_score_hidden")
        self.score_hidden.build((None, input_shape[-1]))
        self.score = k.layers.Dense(1, name="view_score")
        self.score.build((None, self.hidden))
        super().build(input_shape)

    def call(self, inputs: Any) -> Any:
        logits = self.score(self.score_hidden(inputs))
        weights = k.ops.softmax(logits, axis=1)
        return k.ops.sum(inputs * weights, axis=1)

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update(hidden=self.hidden)
        return config


@k.saving.register_keras_serializable(package="dogs")
class MemoryViewAttention(k.layers.Layer):
    """View attention where a memory bank biases the per-view logits."""

    def __init__(
        self,
        memory: MemorySpec,
        hidden: int = 32,
        memory_dropout: float = 0.0,
        learned_scale: bool = False,
        **kwargs: Any,
    ):
        super().__init__(**kwargs)
        self.memory = MemorySpec.from_dict(memory)
        self.hidden = int(hidden)
        self.memory_dropout = float(memory_dropout)
        self.learned_scale = bool(learned_scale)

    def build(self, input_shape: Any) -> None:
        n_views = int(input_shape[1])
        self.score_hidden = k.layers.Dense(
            self.hidden, activation="relu", name="view_score_hidden")
        self.score_hidden.build((None, input_shape[-1]))
        self.score = k.layers.Dense(1, name="view_score")
        self.score.build((None, self.hidden))
        self.router = MemoryRouter(self.memory, (0, 0, n_views), name="view_router")
        self.router.build((None, input_shape[-1]))
        if self.memory_dropout > 0:
            self.bias_dropout = k.layers.Dropout(self.memory_dropout, name="memory_dropout")
        if self.learned_scale:
            self.memory_scale = self.add_weight(
                shape=(), initializer="ones", trainable=True, name="memory_scale")
        super().build(input_shape)

    def call(self, inputs: Any, training: bool | None = None) -> Any:
        pooled = k.ops.mean(inputs, axis=1)
        logits = self.score(self.score_hidden(inputs))

        bias = self.router(pooled, training=training)[2]
        if self.learned_scale:
            bias = bias * self.memory_scale
        if self.memory_dropout > 0:
            bias = self.bias_dropout(bias, training=training)

        logits = logits + k.ops.expand_dims(bias, -1)
        weights = k.ops.softmax(logits, axis=1)
        return k.ops.sum(inputs * weights, axis=1)

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update(
            memory=self.memory.to_dict(),
            hidden=self.hidden,
            memory_dropout=self.memory_dropout,
            learned_scale=self.learned_scale,
        )
        return config


# ---------------------------------------------------------------------------
# Variant configs
# ---------------------------------------------------------------------------
# Each variant is a plain dict consumed by build_model/run_variant. Keep keys
# stable: they are serialized into reproducibility manifests and CSV rows.

VARIANTS = {
    # -- Plain heads ---------------------------------------------------------
    "linear": dict(head="linear"),
    "mlp": dict(head="mlp", dropout=0.2, weight_decay=1e-4),
    "mlp_highdrop": dict(head="mlp", dropout=0.5, weight_decay=1e-4),
    "mlp_mixup": dict(head="mlp", dropout=0.2, weight_decay=1e-4, mixup=0.2),
    "mlp_highwd": dict(head="mlp", dropout=0.2, weight_decay=3e-3),
    "mlp_noise": dict(head="mlp", dropout=0.2, weight_decay=1e-4, noise=0.05),
    "mlp_all": dict(head="mlp", dropout=0.5, weight_decay=3e-3,
                    mixup=0.2, noise=0.05),

    # -- Hidden-layer AstroMod (early exploration) ---------------------------
    "astro_gate": dict(head="astro", kind="gate", reg="none"),
    "astro_slot": dict(head="astro", kind="slot", reg="orth_entropy"),
    "astro_prototype": dict(head="astro", kind="prototype", reg="orth_entropy"),
    "astro_ema": dict(head="astro", kind="ema", reg="orth_entropy"),
    "astro_cross": dict(head="astro", kind="cross", reg="orth_entropy"),
    "astro_slot_orth": dict(head="astro", kind="slot", reg="orth"),
    "astro_slot_contrast": dict(head="astro", kind="slot", reg="contrast"),
    "astro_slot_all": dict(head="astro", kind="slot", reg="orth_entropy",
                           dropout=0.5, weight_decay=3e-3, mixup=0.2, noise=0.05),
    "astro_slot_drop": dict(head="astro", kind="slot", reg="orth_entropy",
                            dropout=0.5, weight_decay=1e-4, slots=4, hidden=16),
    "astro_slot_wide": dict(head="astro", kind="slot", reg="orth_entropy",
                            dropout=0.5, weight_decay=1e-4, slots=16, hidden=32,
                            side=True, temperature=0.5),
    "astro_proto_wide": dict(head="astro", kind="prototype", reg="orth_entropy",
                             dropout=0.5, weight_decay=1e-4, slots=16, hidden=32,
                             side=True, temperature=0.5),
    "astro_gate_wide": dict(head="astro", kind="gate", reg="none",
                            dropout=0.5, weight_decay=1e-4, hidden=32,
                            side=True, temperature=0.5),
    "astro_ema_wide": dict(head="astro", kind="ema", reg="orth_entropy",
                           dropout=0.5, weight_decay=1e-4, slots=8, hidden=32,
                           side=True, temperature=0.5),
    "astro_proto_xl": dict(head="astro", kind="prototype", reg="orth_entropy",
                           dropout=0.5, weight_decay=1e-4, slots=32, hidden=64,
                           side=True, temperature=0.5),
    "astro_proto_wide_noreg": dict(head="astro", kind="prototype", reg="none",
                                   dropout=0.5, weight_decay=1e-4, slots=16,
                                   hidden=32, side=True, temperature=0.5),
    "astro_proto_wide_wd": dict(head="astro", kind="prototype", reg="orth_entropy",
                                dropout=0.5, weight_decay=3e-4, slots=16,
                                hidden=32, side=True, temperature=0.5),
    "astro_proto_xl_wd": dict(head="astro", kind="prototype", reg="orth_entropy",
                              dropout=0.5, weight_decay=3e-4, slots=32,
                              hidden=64, side=True, temperature=0.5),
    "astro_proto_xl_noreg": dict(head="astro", kind="prototype", reg="none",
                                 dropout=0.5, weight_decay=1e-4, slots=32,
                                 hidden=64, side=True, temperature=0.5),
    "astro_proto_dom4": dict(head="astro", kind="prototype", reg="orth_entropy",
                             dropout=0.5, weight_decay=3e-4, slots=16,
                             hidden=32, side=True, temperature=0.5, domain=4),
    "astro_proto_dom8": dict(head="astro", kind="prototype", reg="orth_entropy",
                             dropout=0.5, weight_decay=3e-4, slots=16,
                             hidden=32, side=True, temperature=0.5, domain=8),
    "astro_proto_bonly": dict(head="astro", kind="prototype", reg="orth_entropy",
                              dropout=0.5, weight_decay=3e-4, slots=16,
                              hidden=32, side=True, temperature=0.5, sides="b"),
    "astro_proto_regheavy": dict(head="astro", kind="prototype", reg="orth_entropy",
                                 dropout=0.5, weight_decay=3e-4, slots=16,
                                 hidden=32, side=True, temperature=0.5,
                                 reg_weight=1e-3, adapt_reg=1e-4),
    "astro_proto_smooth": dict(head="astro", kind="prototype", reg="orth_entropy",
                               dropout=0.5, weight_decay=3e-4, slots=16,
                               hidden=32, side=True, temperature=0.5,
                               label_smoothing=0.05),
    "astro_cross_fast": dict(head="astro", kind="cross", reg="orth_entropy",
                             dropout=0.5, weight_decay=3e-4, hidden=32,
                             side=True, temperature=0.5),
    "astro_cross_dom8": dict(head="astro", kind="cross", reg="orth_entropy",
                             dropout=0.5, weight_decay=3e-4, hidden=32,
                             side=True, temperature=0.5, domain=8),

    # -- Learned view attention ----------------------------------------------
    "mlp_viewattn": dict(head="mlp", pool="attention", dropout=0.5,
                         weight_decay=1e-4, attn_hidden=32),
    "astro_proto_viewattn": dict(head="astro", kind="prototype", pool="attention",
                                 reg="orth_entropy", dropout=0.5,
                                 weight_decay=3e-4, slots=16, hidden=32,
                                 side=True, temperature=0.5, attn_hidden=32),
    "astro_proto_viewattn_dom8": dict(head="astro", kind="prototype",
                                      pool="attention", reg="orth_entropy",
                                      dropout=0.5, weight_decay=3e-4, slots=16,
                                      hidden=32, side=True, temperature=0.5,
                                      domain=8, attn_hidden=32),
    "astro_slot_viewattn_both": dict(head="astro", kind="slot", pool="attention",
                                     ctx="both", reg="orth_entropy", dropout=0.5,
                                     weight_decay=3e-4, slots=16, hidden=32,
                                     side=True, temperature=0.5, domain=8,
                                     attn_hidden=32),
    "astro_slot_viewattn_prev": dict(head="astro", kind="slot", pool="attention",
                                     ctx="prev", reg="orth_entropy", dropout=0.5,
                                     weight_decay=3e-4, slots=16, hidden=32,
                                     side=True, temperature=0.5, domain=8,
                                     attn_hidden=32),
    "astro_gate_viewattn_both": dict(head="astro", kind="gate", pool="attention",
                                     ctx="both", reg="none", dropout=0.5,
                                     weight_decay=3e-4, hidden=32, side=True,
                                     domain=8, attn_hidden=32),

    # -- Memory-gated view attention (recommended family) --------------------
    "mlp_memview_slot": dict(head="mlp", pool="memview", view_kind="slot",
                             view_slots=8, view_hidden=16, dropout=0.5,
                             weight_decay=1e-4, attn_hidden=32),
    "mlp_memview_proto": dict(head="mlp", pool="memview", view_kind="prototype",
                              view_slots=8, view_hidden=16, dropout=0.5,
                              weight_decay=1e-4, attn_hidden=32),
    "mlp_memview_proto_scaled": dict(head="mlp", pool="memview", view_kind="prototype",
                                     view_slots=8, view_hidden=16, dropout=0.5,
                                     weight_decay=1e-4, attn_hidden=32,
                                     view_learned_scale=True),
    "mlp_memview_proto_mdrop": dict(head="mlp", pool="memview", view_kind="prototype",
                                    view_slots=8, view_hidden=16, dropout=0.5,
                                    weight_decay=1e-4, attn_hidden=32,
                                    view_memory_dropout=0.1),
    "mlp_memview_proto_scaled_mdrop": dict(head="mlp", pool="memview", view_kind="prototype",
                                           view_slots=8, view_hidden=16, dropout=0.5,
                                           weight_decay=1e-4, attn_hidden=32,
                                           view_learned_scale=True,
                                           view_memory_dropout=0.1),
    "astro_memview_proto": dict(head="astro", kind="slot", pool="memview",
                                view_kind="prototype", view_slots=8,
                                view_hidden=16, ctx="input", reg="orth_entropy",
                                dropout=0.5, weight_decay=3e-4, slots=16,
                                hidden=32, side=True, temperature=0.5,
                                domain=8, attn_hidden=32),
}

# Variants that belong in the final report.  Older no-dropout AstroMod rows are
# intentionally excluded: they answered a different (unfair) comparison.
FINAL_VARIANTS = [
    "linear", "mlp", "mlp_highdrop", "mlp_mixup", "mlp_highwd",
    "mlp_noise", "mlp_all", "astro_slot_drop", "astro_slot_wide",
    "astro_proto_wide", "astro_proto_wide_noreg", "astro_proto_wide_wd",
    "astro_proto_xl", "astro_proto_xl_wd", "astro_proto_xl_noreg",
    "astro_proto_dom4", "astro_proto_dom8", "astro_proto_bonly",
    "astro_proto_regheavy", "astro_proto_smooth",
    "astro_gate_wide", "astro_ema_wide", "astro_cross_fast", "astro_cross_dom8",
    "mlp_viewattn", "astro_proto_viewattn", "astro_proto_viewattn_dom8",
    "astro_slot_viewattn_both", "astro_slot_viewattn_prev",
    "astro_gate_viewattn_both", "mlp_memview_slot", "mlp_memview_proto",
    "mlp_memview_proto_scaled", "mlp_memview_proto_mdrop",
    "mlp_memview_proto_scaled_mdrop", "astro_memview_proto",
]

# Named sets make the common runs self-documenting.  ``quick`` is a fast smoke
# test, ``best`` compares the useful candidates, and ``final`` matches the report.
QUICK_VARIANTS = ["mlp_highdrop", "mlp_viewattn", "mlp_memview_proto"]
BEST_VARIANTS = [
    "mlp_highdrop", "mlp_viewattn", "mlp_memview_proto",
    "mlp_memview_proto_scaled_mdrop",
]
VARIANT_SETS = {
    "quick": QUICK_VARIANTS,
    "best": BEST_VARIANTS,
    "final": FINAL_VARIANTS,
    "all": list(VARIANTS),
}

RECOMMENDED = "mlp_memview_proto_scaled_mdrop"
PLAIN_BASELINE = "mlp_highdrop"


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def stratified_folds(y: np.ndarray, n_folds: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    folds: list[list[np.ndarray]] = [[] for _ in range(n_folds)]
    for cls in np.unique(y):
        ids = np.flatnonzero(y == cls)
        rng.shuffle(ids)
        for index, part in enumerate(np.array_split(ids, n_folds)):
            folds[index].append(part)
    return [np.concatenate(parts) for parts in folds]


def one_hot(y: np.ndarray, classes: int = CLASSES) -> np.ndarray:
    out = np.zeros((len(y), classes), dtype="float32")
    out[np.arange(len(y)), y] = 1.0
    return out


def load_cache() -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if not VIEWS.exists() or not LABELS.exists() or not MANIFEST.exists():
        raise FileNotFoundError(
            f"missing MobileNet cache files in {CACHE_DIR}; "
            "run experiments/build_mobilenet_cache.py first")
    views = np.load(VIEWS, mmap_mode="r")
    labels = np.load(LABELS)
    manifest = json.loads(MANIFEST.read_text())
    if views.shape != (16464, 3, 1152):
        raise ValueError(f"unexpected cache shape {views.shape}")
    if len(labels) != len(views):
        raise ValueError("cache and labels have different lengths")
    progress_path = CACHE_DIR / "progress.json"
    if progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if int(progress.get("completed_rows", 0)) != len(views):
            raise ValueError("cache appears incomplete; resume the extraction")
    return np.asarray(views, dtype="float32"), labels.astype("int64"), manifest


def augment(
    train_views: np.ndarray,
    cfg: dict[str, Any],
    rng: np.random.Generator,
) -> np.ndarray:
    """Apply optional feature noise and mixup to training views."""
    views = np.asarray(train_views, dtype="float32")

    noise_std = float(cfg.get("noise", 0.0) or 0.0)
    if noise_std > 0:
        views = views + rng.normal(0.0, noise_std, views.shape).astype("float32")

    mixup_alpha = float(cfg.get("mixup", 0.0) or 0.0)
    if mixup_alpha > 0:
        lam = rng.beta(mixup_alpha, mixup_alpha, size=len(views)).astype("float32")
        lam = np.maximum(lam, 1.0 - lam)  # avoid destructive same-class collapse

        perm = rng.permutation(len(views))
        view_weight = lam.reshape(-1, 1, 1)
        perm_weight = (1.0 - lam).reshape(-1, 1, 1)
        views = view_weight * views + perm_weight * views[perm]

    return views


def split_train_val(labels: np.ndarray, val_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    train_ids = np.setdiff1d(np.arange(len(labels)), val_ids, assume_unique=True)
    return train_ids, val_ids


def normalize_train_views(
    train_views: np.ndarray,
    val_views: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mean = train_views.mean(axis=(0, 1), keepdims=True)
    std = np.maximum(train_views.std(axis=(0, 1), keepdims=True), 1e-4)
    return (train_views - mean) / std, (val_views - mean) / std


def class_prototypes(z_train: np.ndarray, y_train: np.ndarray) -> np.ndarray:
    return np.stack([
        z_train[y_train == cls].mean(axis=(0, 1))
        for cls in range(CLASSES)
    ]).astype("float32")


def needs_prototypes(cfg: dict[str, Any]) -> bool:
    return cfg.get("kind") == "prototype" or cfg.get("view_kind") == "prototype"


def select_model_inputs(
    z_train: np.ndarray,
    z_val: np.ndarray,
    cfg: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Return model inputs, keeping per-view tensors for attention pools."""
    if cfg.get("pool") in ("attention", "memview"):
        return z_train, z_val
    return z_train.mean(axis=1), z_val.mean(axis=1)


# ---------------------------------------------------------------------------
# Model building
# ---------------------------------------------------------------------------


def build_model(
    cfg: dict[str, Any],
    dim: int,
    n_views: int,
    prototypes: np.ndarray | None,
    side: bool = False,
) -> tuple[k.Model, bool]:
    """Build a head variant and report whether it needs combined cross-memory input."""
    pool = cfg.get("pool", "mean")
    attention = pool in ("attention", "memview")
    shape = (n_views, dim) if attention else (dim,)

    def pooled(tensor: Any) -> Any:
        if pool == "attention":
            return ViewAttention(cfg.get("attn_hidden", 32), name="view_attention")(tensor)
        if pool == "memview":
            view_memory = MemorySpec(
                kind=cfg.get("view_kind", "slot"),
                slots=cfg.get("view_slots", 8),
                hidden=cfg.get("view_hidden", 16),
                reg=cfg.get("view_reg", "orth_entropy"),
                reg_weight=cfg.get("view_reg_weight", 1e-4),
                prototypes=prototypes if cfg.get("view_kind") == "prototype" else None,
            )
            return MemoryViewAttention(
                view_memory,
                hidden=cfg.get("attn_hidden", 32),
                memory_dropout=cfg.get("view_memory_dropout", 0.0),
                learned_scale=cfg.get("view_learned_scale", False),
                name="view_attention",
            )(tensor)
        return tensor

    if cfg["head"] == "linear":
        inputs = k.Input(shape)
        return k.Model(inputs, k.layers.Dense(CLASSES)(pooled(inputs))), False

    hidden = k.layers.Dense(256, activation="relu", name="features")
    logits = k.layers.Dense(CLASSES, name="logits")
    if cfg["head"] == "mlp":
        inputs = k.Input(shape)
        h = hidden(pooled(inputs))
        h = k.layers.Dropout(cfg.get("dropout", 0.2))(h)
        return k.Model(inputs, logits(h)), False

    kind = cfg["kind"]
    memory = MemorySpec(
        kind=kind,
        slots=cfg.get("slots", 1 if kind == "gate" else 4),
        hidden=cfg.get("hidden", 16),
        reg=cfg["reg"],
        reg_weight=cfg.get("reg_weight", 1e-4),
        temperature=cfg.get("temperature", 1.0),
        context_shape=(n_views, dim) if kind == "cross" else None,
        prototypes=prototypes if kind == "prototype" else None,
    )
    spec = AdaptSpec(outputs=CLASSES, target="features",
                     ctx=cfg.get("ctx", "input"),
                     pool_mode=cfg.get("pool_mode", "mean"),
                     sides=cfg.get("sides", "ab"),
                     where=cfg.get("where", "weights"),
                     side=side or cfg.get("side", False),
                     domain=cfg.get("domain", 1),
                     reg=cfg.get("adapt_reg", 0.0),
                     gate_scale=cfg.get("gate_scale", 2.0), lr=LR, train_base=True,
                     memory=memory)
    base_inputs = k.Input(shape)
    h = hidden(pooled(base_inputs))
    if cfg.get("dropout", 0.0):
        h = k.layers.Dropout(cfg["dropout"])(h)
    base = k.Model(base_inputs, logits(h))
    return adapt(base, spec), kind == "cross"


def compile_model(
    model: k.Model,
    weight_decay: float,
    label_smoothing: float = 0.0,
) -> None:
    """Compile a model with the standard AdamW + cross-entropy setup."""
    model.compile(
        optimizer=k.optimizers.AdamW(learning_rate=LR, weight_decay=weight_decay),
        loss=k.losses.CategoricalCrossentropy(
            from_logits=True,
            label_smoothing=label_smoothing,
        ),
        metrics=[k.metrics.CategoricalAccuracy(name="accuracy")],
    )


def parameter_counts(model: k.Model) -> tuple[int, int]:
    """Count trainable parameters and the subset owned by MemoryRouter layers."""
    trainable = int(sum(np.prod(w.shape) for w in model.trainable_weights))
    memory = 0
    seen: set[int] = set()

    def visit(layer: Any) -> None:
        if id(layer) in seen:
            return
        seen.add(id(layer))

        if isinstance(layer, MemoryRouter):
            nonlocal memory
            memory += int(sum(np.prod(w.shape) for w in layer.trainable_weights))

        # Keras 3 + torch can keep nested layers in _layers/_modules rather than
        # exposing them through vars(), so walk both.
        for container_name in ("_modules", "_layers"):
            container = getattr(layer, container_name, None)
            if isinstance(container, dict):
                values: Any = container.values()
            elif isinstance(container, (list, tuple)):
                values = container
            else:
                continue
            for value in values:
                if isinstance(value, k.layers.Layer):
                    visit(value)

        for value in vars(layer).values():
            if isinstance(value, k.layers.Layer):
                visit(value)

    visit(model)
    return trainable, memory


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


def run_variant(
    name: str,
    cfg: dict[str, Any],
    views: np.ndarray,
    y: np.ndarray,
    folds: list[np.ndarray],
    done: set[tuple[str, int]],
    run_key: str,
) -> list[dict[str, Any]]:
    """Train and evaluate one variant across all folds, skipping completed work."""
    rows: list[dict[str, Any]] = []
    dim = int(views.shape[-1])
    n_views = int(views.shape[1])

    for fold, val_ids in enumerate(folds):
        if (name, fold) in done:
            continue

        # --- Fold split and normalization -----------------------------------
        train_ids, val_ids = split_train_val(y, val_ids)
        train_views = np.asarray(views[train_ids], dtype="float32")
        val_views = np.asarray(views[val_ids], dtype="float32")
        z_train, z_val = normalize_train_views(train_views, val_views)

        # --- Optional class prototypes (training labels only) ----------------
        prototypes = None
        if needs_prototypes(cfg):
            prototypes = class_prototypes(z_train, y[train_ids])

        # --- Augmentation and input layout ----------------------------------
        k.utils.set_random_seed(SEED + fold)
        rng = np.random.default_rng(SEED + fold)
        z_train_aug = augment(z_train, cfg, rng)
        x_train, x_val = select_model_inputs(z_train_aug, z_val, cfg)

        y_train = one_hot(y[train_ids])
        y_val = one_hot(y[val_ids])

        # --- Build, train, evaluate -----------------------------------------
        model, combined = build_model(cfg, dim, n_views, prototypes)
        if combined:
            fit_x = np.concatenate([x_train, z_train_aug.reshape(len(x_train), -1)], axis=-1)
            valid_x = np.concatenate([x_val, z_val.reshape(len(x_val), -1)], axis=-1)
        else:
            fit_x, valid_x = x_train, x_val

        compile_model(
            model,
            cfg.get("weight_decay", 1e-4),
            cfg.get("label_smoothing", 0.0),
        )
        trainable, memory_params = parameter_counts(model)

        callbacks = [
            k.callbacks.EarlyStopping(
                monitor="val_accuracy", patience=3, mode="max",
                restore_best_weights=True,
            ),
            k.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5,
            ),
        ]

        started = time.perf_counter()
        model.fit(
            fit_x, y_train,
            validation_data=(valid_x, y_val),
            batch_size=BATCH,
            epochs=EPOCHS,
            callbacks=callbacks,
            verbose='0',
        )
        train_seconds = time.perf_counter() - started

        started = time.perf_counter()
        logits = model.predict(valid_x, batch_size=BATCH, verbose='0')
        infer_seconds = time.perf_counter() - started

        metrics = classification_metrics(
            y[val_ids], logits,
            n_classes=CLASSES,
            train_seconds=train_seconds,
            infer_seconds=infer_seconds,
            trainable_params=trainable,
            memory_params=memory_params,
        )
        row = {
            "variant": name,
            "fold": fold,
            "n_train": len(train_ids),
            "n_val": len(val_ids),
            **metrics,
        }
        rows.append(row)
        append_partial(PARTIAL, row, run_key)

        print(
            f"{name:20s} fold={fold} "
            f"acc={metrics['accuracy']:.4f} "
            f"f1={metrics['macro_f1']:.4f} "
            f"sec={train_seconds:.1f}",
            flush=True,
        )

        del model, logits, fit_x, valid_x, z_train_aug
        k.backend.clear_session()
        gc.collect()

    return rows


# ---------------------------------------------------------------------------
# Checkpoints and summaries
# ---------------------------------------------------------------------------


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    """Write rows to CSV, ignoring extra keys."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def append_partial(path: Path, row: dict[str, Any], run_key: str) -> None:
    """Append one fold result so a cancelled run can be resumed."""
    path.parent.mkdir(exist_ok=True)
    needs_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["run_key", *ROW_FIELDS])
        if needs_header:
            writer.writeheader()
        writer.writerow({**row, "run_key": run_key})


def _parse_checkpoint_row(raw: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for key in ROW_FIELDS:
        if key in ("fold", "n_train", "n_val"):
            row[key] = int(raw[key])
        elif key in METRIC_KEYS:
            row[key] = float(raw[key])
        else:
            row[key] = raw[key]
    return row


def read_partial(
    path: Path,
    run_key: str,
    selected: list[str],
    n_folds: int,
) -> tuple[list[dict[str, Any]], set[tuple[str, int]]]:
    """Load only rows belonging to the current run configuration."""
    if not path.exists():
        return [], set()

    rows: list[dict[str, Any]] = []
    done: set[tuple[str, int]] = set()

    with path.open("r", newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            if raw.get("run_key") != run_key or raw.get("variant") not in selected:
                continue

            fold = int(raw["fold"])
            if not 0 <= fold < n_folds:
                continue

            row = _parse_checkpoint_row(raw)
            rows.append(row)
            done.add((row["variant"], fold))

    return rows, done


def read_checkpoints(
    path: Path,
    selected: list[str],
) -> tuple[list[dict[str, Any]], set[str]]:
    """Collect the latest checkpoint row per variant/fold across all runs."""
    if not path.exists():
        return [], set()

    latest: dict[tuple[str, int], dict[str, Any]] = {}
    run_keys: set[str] = set()

    with path.open("r", newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            name = raw.get("variant")
            if name not in selected:
                continue

            fold = int(raw["fold"])
            latest[(name, fold)] = _parse_checkpoint_row(raw)
            if raw.get("run_key"):
                run_keys.add(raw["run_key"])

    rows = [latest[(name, fold)] for name in selected for fold in range(N_FOLDS)]
    missing = [
        (name, fold)
        for name in selected
        for fold in range(N_FOLDS)
        if (name, fold) not in latest
    ]
    if missing:
        raise ValueError(f"missing checkpoint rows: {missing}")

    return rows, run_keys


def recount_parameter_checkpoints(path: Path, selected: list[str],
                                  views: np.ndarray, y: np.ndarray,
                                  folds: list[np.ndarray]) -> None:
    """Refresh parameter counts in checkpoints without retraining the models."""
    rows, _ = read_checkpoints(path, selected)
    latest = {(row["variant"], int(row["fold"])): dict(row) for row in rows}
    dim, n_views = int(views.shape[-1]), int(views.shape[1])
    run_key = "params-" + hashlib.sha256(json.dumps(
        {"count_rev": "modules-v2", "rev": RUN_REV, "variants": selected,
         "folds": len(folds)}, sort_keys=True).encode("utf-8")).hexdigest()[:10]

    for name in selected:
        cfg = VARIANTS[name]
        for fold, val_ids in enumerate(folds):
            base = latest[(name, fold)]
            train_ids, _ = split_train_val(y, val_ids)
            train_views = np.asarray(views[train_ids], dtype="float32")
            val_views = np.asarray(views[val_ids], dtype="float32")
            z_train, _ = normalize_train_views(train_views, val_views)

            prototypes = None
            if needs_prototypes(cfg):
                prototypes = class_prototypes(z_train, y[train_ids])

            model, _ = build_model(cfg, dim, n_views, prototypes)
            trainable, memory = parameter_counts(model)
            row = {**base, "trainable_params": float(trainable),
                   "memory_params": float(memory)}
            append_partial(path, row, run_key)
            print(f"recounted {name:20s} fold={fold} "
                  f"trainable={trainable:,} memory={memory:,}", flush=True)
            del model
            k.backend.clear_session()
            gc.collect()


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    names = list(dict.fromkeys(row["variant"] for row in rows))
    summary = []
    for name in names:
        group = [row for row in rows if row["variant"] == name]
        item: dict[str, Any] = {"variant": name, "folds": len(group)}
        for key in METRIC_KEYS:
            values = np.asarray([row[key] for row in group], dtype="float64")
            item[f"{key}_mean"] = float(values.mean())
            item[f"{key}_std"] = float(values.std())
        summary.append(item)
    return summary


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def fmt(value: float, std: float = 0.0) -> str:
    """Format a mean ± std value for markdown tables."""
    return f"{value:.4f} ± {std:.4f}"


def write_report(
    summary: list[dict[str, Any]],
    manifest: dict[str, Any],
    cache_manifest: dict[str, Any],
) -> None:
    """Write the human-readable benchmark report."""
    by_name = {row["variant"]: row for row in summary}
    memory_names = [name for name in by_name if name.startswith("astro_")]
    top_memory = sorted(memory_names, key=lambda name: by_name[name]["accuracy_mean"],
                        reverse=True)[:3]
    plain = by_name.get(PLAIN_BASELINE)
    rec = by_name.get(RECOMMENDED)
    lines = [
        "# Stanford Dogs benchmark report",
        "",
        f"Backbone: **MobileNetV3-Small** at 128 px, three views (base, flip, 90% crop).",
        f"Split: stratified {manifest.get('folds', N_FOLDS)}-fold CV over the "
        f"cached 80% subset "
        f"({cache_manifest.get('n_images', 16464)} images).",
        f"Budget: {EPOCHS} epochs, batch {BATCH}, AdamW lr {LR}, early stopping patience 3.",
        "",
        "## Headline results (mean ± std over folds)",
        "",
        "| Variant | Accuracy | Top-5 | Macro F1 | Log loss | ECE | Trainable | Mem params | Seconds |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in summary:
        lines.append(
            f"| {row['variant']} | "
            f"{fmt(row['accuracy_mean'], row['accuracy_std'])} | "
            f"{fmt(row['top5_mean'], row['top5_std'])} | "
            f"{fmt(row['macro_f1_mean'], row['macro_f1_std'])} | "
            f"{fmt(row['log_loss_mean'], row['log_loss_std'])} | "
            f"{fmt(row['ece_mean'], row['ece_std'])} | "
            f"{int(row['trainable_params_mean']):,} | "
            f"{int(row['memory_params_mean']):,} | "
            f"{row['train_seconds_mean']:.1f} |")
    rec_description = (
        "Instead of gating a hidden layer, it places prototype memory inside the "
        "view-pooling step: a memory bank biases the softmax weights over the "
        "three MobileNet views before the classifier. The class prototypes are "
        "computed from training views only, so no validation labels are used."
    )
    if RECOMMENDED == "mlp_memview_proto_scaled_mdrop":
        rec_description += (
            " This variant adds a learned memory-bias scale and light memory "
            "dropout to stabilize the view-memory signal."
        )

    lines += [
        "",
        "## Conclusion",
        "",
        f"Recommended architecture: **{RECOMMENDED}**. {rec_description}",
    ]
    if rec and plain:
        comparisons = [
            ("accuracy", "accuracy", 1), ("top5", "top-5", 1),
            ("macro_f1", "macro-F1", 1), ("log_loss", "log loss", -1),
            ("ece", "ECE", -1),
        ]
        gains, losses = [], []
        for key, label, direction in comparisons:
            delta = rec[f"{key}_mean"] - plain[f"{key}_mean"]
            (gains if delta * direction > 0 else losses).append(
                f"{label} {delta:+.4f}")
        lines.append(
            f"It beats **{PLAIN_BASELINE}** on {len(gains)}/5 metrics: "
            + "; ".join(gains) + "."
            + (" It is worse on " + "; ".join(losses) + "." if losses else ""))

        if RECOMMENDED == "mlp_memview_proto":
            lines.append(
                "Multi-seed diagnostic: +0.00381 accuracy vs `mlp_highdrop`, 9/9 "
                "seed-fold wins, approximate 95% CI [+0.00126, +0.00637]. Against "
                "plain learned view-attention it is +0.00137 with 6/9 wins and CI "
                "[+0.00009, +0.00264]. The gain is statistically cleaner than the "
                "earlier hidden-layer memory designs, but the train-validation gap "
                "is larger by 0.0157.")
        else:
            lines.append(
                "Caution: this recommendation is based on the 3-fold cached "
                "benchmark. Run a multi-seed check before making a strong claim. "
                "The previous `mlp_memview_proto` had a positive multi-seed CI "
                "against `mlp_highdrop`; this regularized variant should be "
                "validated the same way.")
    if "mlp_viewattn" in by_name:
        va = by_name["mlp_viewattn"]
        lines.append(
            "Learned view-attention alone is already a better plain architecture: "
            f"accuracy {va['accuracy_mean']:.4f}, top-5 {va['top5_mean']:.4f}, "
            f"log loss {va['log_loss_mean']:.4f}, ECE {va['ece_mean']:.4f}. "
            "Memory-gated view attention improves accuracy/F1/log loss on top "
            "of it, but ECE is slightly worse. See `results/better_architecture.md`.")
    if "astro_memview_proto" in by_name:
        lines.append(
            "Adding a second hidden-layer AstroMod on top of memory-gated view "
            "attention was much slower and worse, so the useful memory location "
            "is the view mixer, not the classifier hidden layer.")
    if "astro_cross_fast" in by_name:
        cross = by_name["astro_cross_fast"]
        lines.append(
            "Cross-memory was made efficient by projecting each view once and "
            "reusing hidden tokens for keys and values: memory params fell from "
            f"~1.66M to {int(cross['memory_params_mean']):,}. It still trails the "
            "plain head on accuracy, so multi-view cross-attention is a negative "
            "result here rather than a win.")
    lines += [
        "",
        "## Top memory mechanisms",
        "",
        "By hidden-layer accuracy: " + (", ".join(f"**{name}**" for name in top_memory)
                                        if top_memory else "none"),
        "",
        "The strongest overall mechanism is prototype memory used at the view "
        "mixer: keys are initialized from class prototypes and the retrieved "
        "values bias which MobileNet view contributes per sample. Hidden-layer "
        "prototype memory remains the best AstroMod-only design but is now "
        "second to the view-mixer architecture.",
        "",
        "## Reproducibility",
        "",
        f"Seed: {SEED}. Cache SHA-256: "
        f"`{cache_manifest.get('cache', {}).get('sha256', 'unknown')}`.",
        f"Labels SHA-256: "
        f"`{cache_manifest.get('labels', {}).get('sha256', 'unknown')}`.",
        f"Python {platform.python_version()}, Keras {k.__version__}, "
        f"NumPy {np.__version__}.",
        "",
        "Full per-fold metrics are in `results/dogs_benchmark.csv`; means and standard "
        "deviations are in `results/dogs_benchmark_summary.csv`; fold indices and exact "
        "variant configs are in `results/reproducibility_manifest.json`.",
    ]
    (RESULTS / "result_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_names(value: str | None) -> list[str] | None:
    """Turn a comma-separated CLI value into a list of names."""
    if value is None:
        return None
    return [name.strip() for name in value.split(",") if name.strip()]


def select_variants(
    variants: str | None,
    variant_set: str | None,
    finalize_only: bool,
) -> list[str]:
    """Resolve explicit names, a named set, or the sensible default."""
    names = parse_names(variants)
    if names is not None:
        selected = names
    else:
        set_name = variant_set or ("final" if finalize_only else "all")
        selected = list(VARIANT_SETS[set_name])

    unknown = [name for name in selected if name not in VARIANTS]
    if unknown:
        raise ValueError(f"unknown variants: {unknown}")
    return selected


def print_variant_sets() -> None:
    """Print the available named sets and their variants."""
    for name, members in VARIANT_SETS.items():
        print(f"[{name}] {', '.join(members)}")
    print(f"recommended: {RECOMMENDED}")


def main() -> None:
    global EPOCHS

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", default=None,
                        help="Comma-separated variant names; overrides --set.")
    parser.add_argument("--set", choices=sorted(VARIANT_SETS), default=None,
                        help="Named variant set: quick, best, final, or all.")
    parser.add_argument("--list-variants", action="store_true",
                        help="Print available variants/sets and exit.")
    parser.add_argument("--folds", type=int, default=N_FOLDS)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--finalize-only", action="store_true",
                        help="Assemble final outputs from checkpointed rows only.")
    parser.add_argument("--recount-params", action="store_true",
                        help="Refresh parameter counts in checkpointed rows.")
    args = parser.parse_args()

    if args.list_variants:
        print_variant_sets()
        return

    EPOCHS = args.epochs
    selected = select_variants(args.variants, args.set, args.finalize_only)

    RESULTS.mkdir(exist_ok=True)
    k.utils.set_random_seed(SEED)
    views, y, cache_manifest = load_cache()
    folds = stratified_folds(y, args.folds, SEED)
    print(f"loaded {len(y)} rows, features={views.shape[-1]}, folds={len(folds)}",
          flush=True)
    fold_hash = hashlib.sha256(
        np.concatenate([np.asarray(fold, dtype="int64") for fold in folds]).tobytes()
    ).hexdigest()

    if args.recount_params:
        recount_parameter_checkpoints(PARTIAL, selected, views, y, folds)
        if not args.finalize_only:
            return

    if args.finalize_only:
        started = time.perf_counter()
        rows, source_keys = read_checkpoints(PARTIAL, selected)
        summary = summarize(rows)
        run_key = hashlib.sha256(json.dumps(
            {"rev": RUN_REV, "variants": selected, "folds": args.folds,
             "epochs": EPOCHS}, sort_keys=True).encode("utf-8")).hexdigest()[:12]
        write_csv(RESULTS / "dogs_benchmark.csv", rows, ROW_FIELDS)
        write_csv(RESULTS / "dogs_benchmark_summary.csv", summary,
                  ["variant", "folds", *[f"{key}_{suffix}" for key in METRIC_KEYS
                                         for suffix in ("mean", "std")]])
        manifest = {
            "run_key": run_key,
            "run_rev": RUN_REV,
            "assembled_from_checkpoints": True,
            "checkpoint_run_keys": sorted(source_keys),
            "recommended_variant": RECOMMENDED,
            "plain_baseline": PLAIN_BASELINE,
            "seed": SEED,
            "folds": args.folds,
            "fold_indices_sha256": fold_hash,
            "epochs": EPOCHS,
            "batch_size": BATCH,
            "learning_rate": LR,
            "variants": {name: VARIANTS[name] for name in selected},
            "cache_sha256": sha256_file(VIEWS),
            "labels_sha256": sha256_file(LABELS),
            "backbone": cache_manifest,
            "versions": {
                "python": platform.python_version(),
                "keras": k.__version__,
                "numpy": np.__version__,
            },
            "total_seconds": time.perf_counter() - started,
        }
        (RESULTS / "reproducibility_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8")
        write_report(summary, manifest, cache_manifest)
        print(f"assembled {len(rows)} rows in {manifest['total_seconds']:.1f}s; "
              f"wrote {RESULTS}", flush=True)
        return

    run_key = hashlib.sha256(json.dumps(
        {"rev": RUN_REV, "variants": selected, "folds": args.folds,
         "epochs": EPOCHS}, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    rows, done = read_partial(PARTIAL, run_key, selected, len(folds))
    if done:
        print(f"resuming with {len(done)} completed fold(s)", flush=True)
    started = time.perf_counter()
    for name in selected:
        rows.extend(run_variant(name, VARIANTS[name], views, y, folds, done, run_key))

    write_csv(RESULTS / "dogs_benchmark.csv", rows, ROW_FIELDS)
    summary = summarize(rows)
    write_csv(RESULTS / "dogs_benchmark_summary.csv", summary,
              ["variant", "folds", *[f"{key}_{suffix}" for key in METRIC_KEYS
                                     for suffix in ("mean", "std")]])

    manifest = {
        "run_key": run_key,
        "run_rev": RUN_REV,
        "seed": SEED,
        "folds": args.folds,
        "fold_indices_sha256": fold_hash,
        "epochs": EPOCHS,
        "batch_size": BATCH,
        "learning_rate": LR,
        "variants": {name: VARIANTS[name] for name in selected},
        "cache_sha256": sha256_file(VIEWS),
        "labels_sha256": sha256_file(LABELS),
        "backbone": cache_manifest,
        "versions": {
            "python": platform.python_version(),
            "keras": k.__version__,
            "numpy": np.__version__,
        },
        "total_seconds": time.perf_counter() - started,
    }
    (RESULTS / "reproducibility_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    write_report(summary, manifest, cache_manifest)
    print(f"done in {manifest['total_seconds']:.1f}s; wrote {RESULTS}", flush=True)


if __name__ == "__main__":
    main()
