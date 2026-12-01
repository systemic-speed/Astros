"""Shape and identity-start checks for every memory design."""

from __future__ import annotations

import unittest

import numpy as np

from _helpers import make_base, make_data
from cytos import AdaptSpec, AstroMod, MemorySpec, adapt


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


if __name__ == "__main__":
    unittest.main(verbosity=2)
