"""Collapse equivalence and scale-layer checks."""

from __future__ import annotations

import unittest

import numpy as np

from _helpers import make_base, make_data
from cytos import AdaptSpec, ConstScale, MemorySpec, adapt, collapse


class CollapseTests(unittest.TestCase):
    def test_exact_collapse_matches_single_sample(self):
        x, y, _ = make_data(n=96)
        spec = AdaptSpec(outputs=3, target="features", ctx="input", sides="ab",
                         where="weights", side=True,
                         memory=MemorySpec(kind="slot", slots=3, hidden=8))
        model = adapt(make_base(), spec)
        model.fit(x, y, batch_size=32, epochs=2, verbose=0)
        for index in (0, 7):
            sample = x[index:index + 1]
            expected = model.predict(sample, verbose=0)
            folded = collapse(model, make_base(), sample, fold="exact")
            np.testing.assert_allclose(folded.predict(sample, verbose=0),
                                       expected, atol=5e-4)

    def test_cross_exact_collapse_matches_single_sample(self):
        from cytos import MemorySpec

        x, y, rng = make_data(n=96)
        tokens = rng.normal(size=(len(x), 3, 8)).astype("float32")
        combined = np.concatenate([x, tokens.reshape(len(x), -1)], axis=-1)
        spec = AdaptSpec(outputs=3, target="features", ctx="input", sides="ab",
                         where="weights",
                         memory=MemorySpec(kind="cross", hidden=8,
                                           context_shape=(3, 8)))
        base = make_base()
        model = adapt(base, spec)
        model.fit(combined, y, batch_size=32, epochs=1, verbose=0)
        sample = combined[3:4]
        expected = model.predict(sample, verbose=0)
        folded = collapse(model, base, sample, fold="exact")
        np.testing.assert_allclose(folded.predict(x[3:4], verbose=0),
                                   expected, atol=5e-4)

    def test_average_collapse_runs_and_keeps_output_scale(self):
        x, y, _ = make_data(n=96)
        spec = AdaptSpec(outputs=3, target="features", ctx="input", sides="b",
                         where="outputs",
                         memory=MemorySpec(kind="gate", slots=1, hidden=6))
        model = adapt(make_base(), spec)
        model.fit(x, y, batch_size=32, epochs=1, verbose=0)
        folded = collapse(model, make_base(), x, fold="average")
        self.assertTrue(any(isinstance(layer, ConstScale) for layer in folded.layers))
        self.assertEqual(folded.predict(x, verbose=0).shape, (len(x), 3))


if __name__ == "__main__":
    unittest.main(verbosity=2)
