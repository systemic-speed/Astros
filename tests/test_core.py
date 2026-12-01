"""Shape and identity-start checks for every memory design."""

from __future__ import annotations

import unittest

import keras as k
import numpy as np

from _helpers import make_base, make_data
from cytos import AdaptSpec, AstroMod, MemorySpec, adapt, routing


class CoreTests(unittest.TestCase):
    def test_all_memory_kinds_start_identity_and_match_shapes(self):
        x, _, rng = make_data()
        prototypes = x[:12]
        for kind in ("gate", "slot", "prototype", "ema"):
            with self.subTest(kind=kind):
                spec = AdaptSpec(
                    outputs=3, target="features", ctx="input", sides="ab",
                    memory=MemorySpec(kind=kind, slots=3, hidden=8,
                                      prototypes=prototypes if kind == "prototype" else None),
                )
                base = make_base()
                adapted = adapt(base, spec)
                before = base.predict(x, verbose=0)
                after = adapted.predict(x, verbose=0)
                np.testing.assert_allclose(after, before, atol=2e-3)
                self.assertEqual(after.shape[-1], 3)
                astro = next(layer for layer in adapted.layers if isinstance(layer, AstroMod))
                self.assertEqual(astro.spec.memory.kind, kind)

    def test_output_gate_path_shapes(self):
        x, y, _ = make_data()
        spec = AdaptSpec(outputs=3, target="features", ctx="both", sides="b",
                         where="outputs", side=True,
                         memory=MemorySpec(kind="slot", slots=2, hidden=6))
        adapted = adapt(make_base(), spec)
        adapted.fit(x, y, batch_size=32, epochs=1, verbose=0)
        self.assertEqual(adapted.predict(x, verbose=0).shape, (len(x), 3))

    def test_cross_attention_uses_external_context(self):
        x, y, rng = make_data()
        tokens = rng.normal(size=(len(x), 3, 8)).astype("float32")
        combined = np.concatenate([x, tokens.reshape(len(x), -1)], axis=-1)
        spec = AdaptSpec(outputs=3, target="features", ctx="prev", sides="ab",
                         memory=MemorySpec(kind="cross", slots=3, hidden=8,
                                           context_shape=(3, 8)))
        base = make_base()
        adapted = adapt(base, spec)
        np.testing.assert_allclose(adapted.predict(combined, verbose=0),
                                   base.predict(x, verbose=0), atol=2e-3)
        adapted.fit(combined, y, batch_size=32, epochs=1, verbose=0)
        self.assertEqual(adapted.predict(combined, verbose=0).shape, (len(x), 3))

    def test_sequential_model_is_adapted(self):
        x, _, _ = make_data()
        seq = k.Sequential([
            k.Input((8,)),
            k.layers.Dense(12, activation="relu", name="features"),
            k.layers.Dense(3, name="logits"),
        ])
        adapted = adapt(seq, AdaptSpec(outputs=3, target="features",
                                       memory=MemorySpec(kind="gate", hidden=6)))
        np.testing.assert_allclose(adapted.predict(x, verbose=0),
                                   seq.predict(x, verbose=0), atol=2e-3)

    def test_prototype_keys_are_drawn_from_prototypes(self):
        x, _, _ = make_data()
        prototypes = x[:12]
        spec = AdaptSpec(outputs=3, target="features", ctx="input",
                         memory=MemorySpec(kind="prototype", slots=4, hidden=8,
                                           prototypes=prototypes))
        adapted = adapt(make_base(), spec)
        router = next(l for l in adapted.layers if isinstance(l, AstroMod)).router
        projected = k.ops.convert_to_numpy(router.query(prototypes))
        keys = k.ops.convert_to_numpy(router.keys)
        distances = ((keys[:, None, :] - projected[None, :, :]) ** 2).sum(-1).min(-1)
        np.testing.assert_allclose(distances, 0.0, atol=1e-10)

    def test_routing_selects_router_by_index(self):
        x, y, _ = make_data()
        inputs = k.Input((8,))
        h1 = k.layers.Dense(12, activation="relu", name="features")(inputs)
        h2 = k.layers.Dense(10, activation="relu", name="hidden2")(h1)
        base = k.Model(inputs, k.layers.Dense(3, name="logits")(h2))
        spec = AdaptSpec(outputs=3, target=["features", "hidden2"], ctx="input",
                         memory=MemorySpec(kind="slot", slots=3, hidden=8))
        adapted = adapt(base, spec)
        first = routing(adapted, x)
        second = routing(adapted, x, index=1)
        self.assertEqual(first.shape, (len(x), 3))
        np.testing.assert_allclose(first, routing(adapted, x, index=0))
        self.assertFalse(np.allclose(first, second))
        with self.assertRaises(ValueError):
            routing(adapted, x, index=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
