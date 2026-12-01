"""Tests for the small convenience API."""

from __future__ import annotations

import unittest

import keras as k
import numpy as np

import _helpers  # noqa: F401  # sets sys.path and Keras backend
from cytos import (AdaptSpec, MemorySpec, list_memory_kinds, make_memory,
                   make_spec, quick_adapt)


class EasyApiTests(unittest.TestCase):
    def test_memory_presets_are_validated(self):
        for kind in list_memory_kinds():
            with self.subTest(kind=kind):
                options = {"context_shape": (3, 8)} if kind == "cross" else {}
                memory = make_memory(kind, **options)
                self.assertIsInstance(memory, MemorySpec)
                self.assertEqual(memory.kind, kind)

    def test_make_spec_round_trips(self):
        spec = make_spec(
            3,
            memory="prototype",
            memory_options={"prototypes": np.zeros((3, 8), dtype="float32")},
            ctx="input",
        )
        self.assertIsInstance(spec, AdaptSpec)
        restored = AdaptSpec.from_dict(spec.to_dict())
        self.assertEqual(restored.outputs, 3)
        self.assertEqual(restored.memory.kind, "prototype")
        self.assertEqual(restored.memory.prototypes.shape, (3, 8))

    def test_quick_adapt_starts_as_identity(self):
        x, _, _ = _helpers.make_data(n=8, dim=8, classes=3)
        base = _helpers.make_base(dim=8, hidden=12, classes=3)
        before = k.ops.convert_to_numpy(base(x))
        adapted = quick_adapt(base, outputs=3, memory="slot", target="features")
        after = k.ops.convert_to_numpy(adapted(x))
        self.assertEqual(after.shape, (8, 3))
        np.testing.assert_allclose(before, after, atol=1e-5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
