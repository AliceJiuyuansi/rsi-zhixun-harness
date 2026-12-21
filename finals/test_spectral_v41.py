"""A: perturbation cost is training-only and keeps inference coordinates."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from baselines.data import CW_SCHEMA
from evidence import TrainingSplit
import signals


class SpectralPenalty(unittest.TestCase):
    def setUp(self):
        self.parent = SimpleNamespace(meta=dict(
            task="classification", profile="A", paths=CW_SCHEMA,
            classes=["Normal", "Inner", "Ball", "Outer"]))
        rng = np.random.default_rng(41)
        self.x = rng.normal(size=(80, 102))
        self.y = np.arange(80) % 4

    def train(self, x):
        split = TrainingSplit(x=x, y=self.y[:len(x)], sha256="synthetic")
        return signals.fit(self.parent, split, signals.PLANS["A"]["A0"]).meta

    def test_centers_and_cost(self):
        before = self.x.copy()
        result = self.train(self.x)
        head = result["signal_v5"]
        self.assertEqual(head["spectral_penalty"], "tilt_speed_v41")
        features = signals.design(self.x, "A", head)
        np.testing.assert_array_equal(before, self.x)
        self.assertNotIn("signal_v5", self.parent.meta)
        np.testing.assert_allclose(head["mean"], features.mean(0))
        np.testing.assert_allclose(head["scale"], features.std(0))
        target = np.eye(4)[self.y]
        np.testing.assert_allclose(head["bias"], target.mean(0))
        z = (features - head["mean"]) / head["scale"]
        unpenalized = np.linalg.solve(z.T @ z + head["spec"]["ridge"] * np.eye(96),
                                        z.T @ (target - head["bias"]))
        cost = signals._cwru_penalty(features, features.std(0))
        np.testing.assert_allclose(cost, cost.T)
        self.assertGreaterEqual(np.linalg.eigvalsh(cost).min(), -1e-10)
        risk = lambda w: np.sum(w * (cost @ w))
        self.assertLess(risk(np.asarray(head["weights"])), risk(unpenalized))

    def test_gain_invariance_and_small_sample_fallback(self):
        scaled = self.x.copy()
        scaled[:, 6:70] += 2*np.log(3)
        scaled[:, 70:] += 4*np.log(3)
        left = signals.predict_head(self.train(self.x), self.x)
        right = signals.predict_head(self.train(scaled), scaled)
        np.testing.assert_allclose(left, right, rtol=1e-12, atol=1e-12)
        small = self.train(self.x[:8])
        self.assertNotIn("spectral_penalty", small["signal_v5"])
        self.assertTrue(np.isfinite(signals.predict_head(small, scaled)).all())


if __name__ == "__main__":
    unittest.main()
