"""Serialization and validation tests for the clean API."""

from __future__ import annotations

import os
import tempfile
import unittest

import keras as k
import numpy as np

from _helpers import make_base, make_data
from cytos import AdaptSpec, AstroMod, MemorySpec, adapt


class ConfigTests(unittest.TestCase):
    def test_memory_spec_round_trip(self):
        spec = MemorySpec(kind="prototype", slots=5, hidden=9, reg="contrast",
                          reg_weight=0.02, noise=0.01, temperature=0.5,
                          ema_decay=0.8, prototypes=np.ones((7, 4), dtype="float32"))
        restored = MemorySpec.from_dict(spec.to_dict())
        for field in ("kind", "slots", "hidden", "reg", "reg_weight", "noise",
                      "temperature", "ema_decay", "context_shape"):
            self.assertEqual(getattr(restored, field), getattr(spec, field))
        np.testing.assert_array_equal(restored.prototypes, spec.prototypes)

    def test_adapt_spec_round_trip(self):
        spec = AdaptSpec(outputs=120, target=["features", 0], ctx="all",
                         sides="ab", where="outputs", lr=3e-4,
                         memory=MemorySpec(kind="slot", slots=4))
        restored = AdaptSpec.from_dict(spec.to_dict())
        self.assertEqual(restored, spec)

    def test_astro_mod_config_round_trip(self):
        spec = AdaptSpec(outputs=3, target="features", ctx="input",
                         memory=MemorySpec(kind="ema", slots=2, hidden=6))
        adapted = adapt(make_base(), spec)
        layer = next(l for l in adapted.layers if isinstance(l, AstroMod))
        restored = AstroMod.from_config(layer.get_config())
        self.assertEqual(restored.spec, spec)
        self.assertEqual(restored.kind, layer.kind)

    def test_invalid_specs_raise(self):
        with self.assertRaises(ValueError):
            MemorySpec(kind="unknown")
        with self.assertRaises(ValueError):
            MemorySpec(kind="cross")
        with self.assertRaises(ValueError):
            MemorySpec(kind="slot", slots=0)
        with self.assertRaises(ValueError):
            AdaptSpec(outputs=0)
        with self.assertRaises(ValueError):
            AdaptSpec(outputs=3, demod=True, where="outputs")
        with self.assertRaises(ValueError):
            AdaptSpec(outputs=3, ctx="external")
        with self.assertRaises(ValueError):
            MemorySpec(kind="prototype")

    def test_specs_with_prototypes_compare_by_value(self):
        protos = np.ones((4, 8), dtype="float32")
        spec = AdaptSpec(outputs=3, memory=MemorySpec(kind="prototype", prototypes=protos))
        self.assertEqual(AdaptSpec.from_dict(spec.to_dict()), spec)
        other = spec.with_(memory=spec.memory.with_(prototypes=protos * 2))
        self.assertNotEqual(other, spec)

    def test_keras_save_load_keeps_predictions(self):
        x, y, _ = make_data(n=32)
        spec = AdaptSpec(outputs=3, target="features", ctx="input",
                         memory=MemorySpec(kind="slot", slots=3, hidden=8))
        model = adapt(make_base(), spec)
        model.fit(x, y, batch_size=16, epochs=1, verbose=0)
        expected = model.predict(x, verbose=0)
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "adapted.keras")
            model.save(path)
            loaded = k.models.load_model(path)
        np.testing.assert_allclose(loaded.predict(x, verbose=0), expected, atol=1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
