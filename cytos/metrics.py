"""Small NumPy-only metric helpers used by the Stanford Dogs benchmark."""

from __future__ import annotations

from typing import Any

import numpy as np


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis."""
    values = np.asarray(logits, dtype="float64")
    values = values - values.max(axis=-1, keepdims=True)
    exp = np.exp(values)
    return exp / exp.sum(axis=-1, keepdims=True)


def topk_accuracy(y_true: np.ndarray, logits: np.ndarray, k: int = 5) -> float:
    """Top-k accuracy from logits."""
    y = np.asarray(y_true, dtype="int64")
    k = min(int(k), logits.shape[-1])
    top = np.argpartition(logits, -k, axis=-1)[:, -k:]
    return float(np.mean(np.any(top == y[:, None], axis=-1)))


def macro_f1(y_true: np.ndarray, logits: np.ndarray, n_classes: int | None = None) -> float:
    """Macro-averaged F1 over classes present in the labels or ``n_classes``."""
    y = np.asarray(y_true, dtype="int64")
    pred = np.asarray(logits).argmax(-1).astype("int64")
    classes = np.arange(n_classes or max(int(y.max()) + 1, int(pred.max()) + 1))
    scores: list[float] = []
    for cls in classes:
        tp = np.sum((pred == cls) & (y == cls))
        fp = np.sum((pred == cls) & (y != cls))
        fn = np.sum((pred != cls) & (y == cls))
        denom = 2 * tp + fp + fn
        scores.append(0.0 if denom == 0 else 2 * tp / denom)
    return float(np.mean(scores))


def log_loss(y_true: np.ndarray, logits: np.ndarray) -> float:
    """Multiclass cross-entropy from logits."""
    y = np.asarray(y_true, dtype="int64")
    probs = np.clip(softmax(logits), 1e-12, 1.0)
    return float(-np.mean(np.log(probs[np.arange(len(y)), y])))


def expected_calibration_error(y_true: np.ndarray, logits: np.ndarray,
                               n_bins: int = 15) -> float:
    """ECE using equal-width confidence bins."""
    y = np.asarray(y_true, dtype="int64")
    probs = softmax(logits)
    confidence = probs.max(axis=-1)
    prediction = probs.argmax(axis=-1)
    correct = prediction == y
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for start, end in zip(edges[:-1], edges[1:]):
        mask = (confidence > start) & (confidence <= end)
        if not np.any(mask):
            continue
        ece += (mask.sum() / len(y)) * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def fit_temperature(logits: np.ndarray, y_true: np.ndarray,
                     grid_size: int = 200) -> float:
    """Find a temperature T that minimizes log loss on the given split.

    This is a simple post-hoc calibration diagnostic. It does not change
    predictions/accuracy, only confidence calibration. Use on a validation split
    (or report it as an optimistic diagnostic if fit on the same split).
    """
    y = np.asarray(y_true, dtype="int64")
    values = np.asarray(logits, dtype="float64")
    temps = np.exp(np.linspace(np.log(0.25), np.log(4.0), grid_size))

    best_temp = 1.0
    best_loss = float("inf")
    for temp in temps:
        loss = log_loss(y, values / temp)
        if loss < best_loss:
            best_loss = loss
            best_temp = float(temp)
    return best_temp


def classification_metrics(y_true: np.ndarray, logits: np.ndarray,
                           n_classes: int | None = None, **extra: Any) -> dict[str, float]:
    """All headline metrics for one evaluation split."""
    y = np.asarray(y_true, dtype="int64")
    pred = np.asarray(logits).argmax(-1)
    result = {
        "accuracy": float(np.mean(pred == y)),
        "top5": topk_accuracy(y, logits, 5),
        "macro_f1": macro_f1(y, logits, n_classes),
        "log_loss": log_loss(y, logits),
        "ece": expected_calibration_error(y, logits),
    }
    result.update({key: float(value) for key, value in extra.items()})
    return result


def temperature_scaled_metrics(y_true: np.ndarray, logits: np.ndarray,
                               n_classes: int | None = None) -> dict[str, float]:
    """Compute calibration metrics after post-hoc temperature scaling.

    Useful for debugging the known ECE weakness of memory-gated view attention.
    Accuracy/top-k/F1 are unchanged by scalar temperature scaling.
    """
    temp = fit_temperature(logits, y_true)
    scaled = np.asarray(logits, dtype="float64") / temp
    return {
        "temperature": float(temp),
        "log_loss_scaled": log_loss(y_true, scaled),
        "ece_scaled": expected_calibration_error(y_true, scaled),
    }
