"""Sanity checks for the NumPy metric helpers."""

from __future__ import annotations

import unittest

import numpy as np

import _helpers  # noqa: F401  # sets sys.path and Keras backend
from cytos.metrics import classification_metrics, log_loss, topk_accuracy


class MetricTests(unittest.TestCase):
    def test_perfect_predictions(self):
        logits = np.eye(4, dtype="float32") * 10
        y = np.arange(4)
        metrics = classification_metrics(y, logits, n_classes=4)
        self.assertAlmostEqual(metrics["accuracy"], 1.0)
        self.assertAlmostEqual(metrics["top5"], 1.0)
        self.assertAlmostEqual(metrics["macro_f1"], 1.0)
        self.assertLess(metrics["log_loss"], 1e-3)
        self.assertLess(metrics["ece"], 1e-3)

    def test_top5_and_log_loss_order(self):
        y = np.array([0, 1])
        logits = np.array([[5.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                           [0.0, 5.0, 1.0, 0.0, 0.0, 0.0]])
        self.assertAlmostEqual(topk_accuracy(y, logits, 5), 1.0)
        self.assertGreater(log_loss(y, logits), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
