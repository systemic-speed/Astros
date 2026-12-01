"""Sanity checks for the NumPy metric helpers."""

from __future__ import annotations

import unittest

import numpy as np

import _helpers  # noqa: F401  # sets sys.path and Keras backend
from cytos.metrics import (classification_metrics, expected_calibration_error,
                           fit_temperature, log_loss, macro_f1,
                           temperature_scaled_metrics, topk_accuracy)


class MetricTests(unittest.TestCase):
    def test_overconfident_wrong_predictions_have_large_ece(self):
        y = np.array([0, 1, 0, 1])
        logits = np.tile([10.0, 0.0], (4, 1))
        self.assertAlmostEqual(expected_calibration_error(y, logits), 0.5, delta=1e-3)

    def test_temperature_softens_overconfident_logits(self):
        y = np.array([0, 1, 0, 1])
        logits = np.tile([10.0, 0.0], (4, 1))
        temp = fit_temperature(logits, y)
        self.assertGreater(temp, 1.0)
        self.assertLess(log_loss(y, logits / temp), log_loss(y, logits))
        scaled = temperature_scaled_metrics(y, logits, temp)
        self.assertLess(scaled["ece_scaled"], expected_calibration_error(y, logits))

    def test_macro_f1_counts_missed_classes_as_zero(self):
        y = np.array([0, 0, 1, 1])
        logits = np.tile([1.0, 0.0], (4, 1))
        self.assertAlmostEqual(macro_f1(y, logits), 1.0 / 3.0)

    def test_topk_larger_than_class_count_is_clipped(self):
        y = np.array([0, 2])
        logits = np.array([[0.1, 0.5, 0.2], [0.3, 0.1, 0.9]])
        self.assertAlmostEqual(topk_accuracy(y, logits, 10), 1.0)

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
