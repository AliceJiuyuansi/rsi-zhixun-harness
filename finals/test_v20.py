"""Lifetime experts, projected-state isolation and the carry-over gate."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_v13 import TrainingSplit, adaptation, drift, head, np, rows
import kinetics


class Lifetime(unittest.TestCase):
    def test_training_only(self):
        y = np.r_[np.arange(80., -1., -1.), np.arange(72., -1., -1.)]
        fit = TrainingSplit(y=y)
        groups = np.split(np.arange(len(y)), [81])
        health = .01*y
        self.assertRaises(ValueError, kinetics.estimate, dict(fit), groups, health)
        self.assertRaises(ValueError, kinetics.estimate, TrainingSplit(y=y, projected=True), groups, health)
        stats = kinetics.estimate(fit, groups, health)
        self.assertEqual(stats["length"], 76.)
        self.assertAlmostEqual(stats["rate"], .01)
        self.assertIsNone(kinetics.estimate(fit, groups, np.zeros_like(y)))

    def test_independent(self):
        spec = dict(life=dict(length=79., peak=.8, rate=.012), mode="hard")
        cols = np.array([[65., .81, 65., 75., 70., -.01, -8.],
                         [65., .81, 65., 51., 62., -.01, 8.],
                         [23., .44, 25., 12., 25., -.01, 9.]])
        def run(x):
            return kinetics.select(spec, *x.T)
        out = run(cols)
        self.assertGreater(out[0], out[1])
        self.assertEqual(out[2], 23.)
        np.testing.assert_allclose(out, run(cols[::-1])[::-1])
        np.testing.assert_allclose(out, [run(x[None])[0] for x in cols])

    def test_clean_parent_for_every_method(self):
        prior = dict(head(), transfer=9, revision=14, plateau=True, fleet={"response": True})
        t = rows([65, 62, 59, 56])
        t["x"] = np.column_stack((t["x"], [72., 68., 63., 60.]))
        def update(h, key):
            candidate = deepcopy(h)
            adaptation.calibrate("C", candidate, t, drift.updates("C", h, 4)[key])
            return candidate
        h = update(prior, "A7")
        self.assertAlmostEqual(h["bridge"]["error"], np.median(t["y"]-t["x"][:, 3]))
        other = update(prior, "A6")
        self.assertIn("glide", other)
        self.assertNotIn("glide", other["bank"][-1])
        t["y"] -= 14.
        child = update(h, "A7")
        self.assertIn("velocity", child)
        self.assertNotIn("bridge", child)
        t["y"] -= 12.
        clean = deepcopy(child)
        clean.pop("velocity")
        for key in ("A0", "A2", "A3", "A6", "A7"):
            self.assertEqual(update(clean, key), update(child, key))

    def test_carry_veto(self):
        metrics = dict(rmse=2., worst_loss=3., historic_rmse=1.)
        h = dict(velocity=dict(target=42.), bank=[dict(mode="window")])
        model = SimpleNamespace(meta=dict(signal_v5=h))
        review = dict(passed=True, validation=True, risk=None)
        carry = dict(passed=False, risk="double_wear", reason="forward_risk")
        with patch.object(drift, "measure", return_value=metrics), patch.object(
                drift, "forward_review", return_value=carry):
            drift.cross_review(model, model, {}, metrics, metrics, {}, review)
        self.assertFalse(review["passed"])
        self.assertIn("velocity", h)


if __name__ == "__main__":
    unittest.main()
