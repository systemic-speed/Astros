"""Overfitting/robustness check for the Stanford Dogs head benchmark.

Trains the selected variants across several seeds and records the train/validation
gap at each model's best validation epoch.  This is a diagnostic script: it never
rewrites the headline benchmark outputs.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ.setdefault("KERAS_BACKEND", "torch")

import argparse
import csv
import gc
import json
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

import run_dogs_benchmark as bench

RESULTS = bench.RESULTS
SUMMARY = RESULTS / "dogs_overfit_check.csv"
HISTORY = RESULTS / "dogs_overfit_history.csv"

ROBUST_VARIANTS = ["mlp_highdrop", "astro_proto_wide_wd"]
VARIANT_SETS = {
    "robust": ROBUST_VARIANTS,
    "best": bench.BEST_VARIANTS,
}


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def run_one(
    name: str,
    cfg: dict[str, Any],
    seed: int,
    views: np.ndarray,
    y: np.ndarray,
    folds: list[np.ndarray],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run one variant/seed across folds and collect summary + per-epoch history."""
    summary_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []
    dim = int(views.shape[-1])
    n_views = int(views.shape[1])

    for fold, val_ids in enumerate(folds):
        train_ids, val_ids = bench.split_train_val(y, val_ids)
        train_views = np.asarray(views[train_ids], dtype="float32")
        val_views = np.asarray(views[val_ids], dtype="float32")
        z_train, z_val = bench.normalize_train_views(train_views, val_views)

        prototypes = None
        if bench.needs_prototypes(cfg):
            prototypes = bench.class_prototypes(z_train, y[train_ids])

        run_seed = seed + fold
        k.utils.set_random_seed(run_seed)
        rng = np.random.default_rng(run_seed)

        z_train_aug = bench.augment(z_train, cfg, rng)
        x_train, x_val = bench.select_model_inputs(z_train_aug, z_val, cfg)
        y_train = bench.one_hot(y[train_ids])
        y_val = bench.one_hot(y[val_ids])

        model, combined = bench.build_model(cfg, dim, n_views, prototypes)
        if combined:
            fit_x = np.concatenate([x_train, z_train_aug.reshape(len(x_train), -1)], axis=-1)
            valid_x = np.concatenate([x_val, z_val.reshape(len(x_val), -1)], axis=-1)
        else:
            fit_x, valid_x = x_train, x_val
        bench.compile_model(model, cfg.get("weight_decay", 1e-4),
                            cfg.get("label_smoothing", 0.0))

        callbacks = [
            k.callbacks.EarlyStopping(monitor="val_accuracy", patience=3,
                                      mode="max", restore_best_weights=True),
            k.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                          patience=2, min_lr=1e-5),
        ]
        started = time.perf_counter()
        fit = model.fit(fit_x, y_train, validation_data=(valid_x, y_val),
                        batch_size=bench.BATCH, epochs=bench.EPOCHS,
                        callbacks=callbacks, verbose='0')
        train_seconds = time.perf_counter() - started
        hist = fit.history
        best = int(np.argmax(hist["val_accuracy"]))
        last = len(hist["val_accuracy"]) - 1

        summary_rows.append({
            "variant": name,
            "seed": seed,
            "fold": fold,
            "epochs": last + 1,
            "best_epoch": best + 1,
            "best_val_accuracy": float(hist["val_accuracy"][best]),
            "train_accuracy_at_best": float(hist["accuracy"][best]),
            "accuracy_gap_at_best": float(hist["accuracy"][best] - hist["val_accuracy"][best]),
            "best_val_loss": float(hist["val_loss"][best]),
            "train_loss_at_best": float(hist["loss"][best]),
            "final_val_accuracy": float(hist["val_accuracy"][last]),
            "final_train_accuracy": float(hist["accuracy"][last]),
            "final_accuracy_gap": float(hist["accuracy"][last] - hist["val_accuracy"][last]),
            "train_seconds": train_seconds,
        })
        for epoch in range(last + 1):
            history_rows.append({
                "variant": name,
                "seed": seed,
                "fold": fold,
                "epoch": epoch + 1,
                "train_accuracy": float(hist["accuracy"][epoch]),
                "val_accuracy": float(hist["val_accuracy"][epoch]),
                "accuracy_gap": float(hist["accuracy"][epoch] - hist["val_accuracy"][epoch]),
                "train_loss": float(hist["loss"][epoch]),
                "val_loss": float(hist["val_loss"][epoch]),
            })

        print(f"{name:22s} seed={seed} fold={fold} "
              f"best_val={hist['val_accuracy'][best]:.4f} "
              f"train_at_best={hist['accuracy'][best]:.4f} "
              f"gap={hist['accuracy'][best] - hist['val_accuracy'][best]:.4f} "
              f"epochs={last + 1}", flush=True)

        del model, fit_x, valid_x, z_train_aug
        k.backend.clear_session()
        gc.collect()
    return summary_rows, history_rows


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    """Write rows to CSV, ignoring extra keys."""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", default=None,
                        help="Comma-separated variant names; overrides --set.")
    parser.add_argument("--set", choices=sorted(VARIANT_SETS), default=None,
                        help="Named variant set: robust or best.")
    parser.add_argument("--list-variants", action="store_true",
                        help="Print available variants/sets and exit.")
    parser.add_argument("--seeds", default="7,13,42")
    parser.add_argument("--tag", default="", help="suffix for output filenames")
    args = parser.parse_args()

    if args.list_variants:
        for name, members in VARIANT_SETS.items():
            print(f"[{name}] {', '.join(members)}")
        return

    suffix = f"_{args.tag}" if args.tag else ""

    names = bench.parse_names(args.variants)
    if names is None:
        names = list(VARIANT_SETS[args.set or "robust"])
    seeds = [int(value.strip()) for value in args.seeds.split(",") if value.strip()]
    unknown = [name for name in names if name not in bench.VARIANTS]
    if unknown:
        raise ValueError(f"unknown variants: {unknown}")

    RESULTS.mkdir(exist_ok=True)
    k.utils.set_random_seed(bench.SEED)
    views, y, _ = bench.load_cache()
    folds = bench.stratified_folds(y, bench.N_FOLDS, bench.SEED)
    print(f"loaded {len(y)} rows; checking {len(names)} variants over {seeds}", flush=True)

    summary: list[dict[str, Any]] = []
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    for seed in seeds:
        for name in names:
            rows, epochs = run_one(name, bench.VARIANTS[name], seed, views, y, folds)
            summary.extend(rows)
            history.extend(epochs)

    summary_path = RESULTS / f"dogs_overfit_check{suffix}.csv"
    history_path = RESULTS / f"dogs_overfit_history{suffix}.csv"
    manifest_path = RESULTS / f"dogs_overfit_manifest{suffix}.json"
    write_csv(summary_path, summary, [
        "variant", "seed", "fold", "epochs", "best_epoch", "best_val_accuracy",
        "train_accuracy_at_best", "accuracy_gap_at_best", "best_val_loss",
        "train_loss_at_best", "final_val_accuracy", "final_train_accuracy",
        "final_accuracy_gap", "train_seconds",
    ])
    write_csv(history_path, history, [
        "variant", "seed", "fold", "epoch", "train_accuracy", "val_accuracy",
        "accuracy_gap", "train_loss", "val_loss",
    ])
    manifest_path.write_text(
        json.dumps({
            "variants": names,
            "seeds": seeds,
            "folds": bench.N_FOLDS,
            "epochs": bench.EPOCHS,
            "batch_size": bench.BATCH,
            "learning_rate": bench.LR,
            "configs": {name: bench.VARIANTS[name] for name in names},
            "total_seconds": time.perf_counter() - started,
        }, indent=2),
        encoding="utf-8",
    )
    print(f"done in {time.perf_counter() - started:.1f}s; wrote "
          f"{summary_path.name} and {history_path.name}", flush=True)


if __name__ == "__main__":
    main()
