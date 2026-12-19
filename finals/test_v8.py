"""Bounded C corrections and negative divergence, independent of the development folds."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).parent/"src"))
# Pre-clock C menus, cache and thermal features belong to the frozen implementation.
sys.path.insert(0, str(Path(__file__).resolve().parent/"variants/lora_ver23/src"))
from evidence import TrainingSplit
import drift


class TestEngineGuard(unittest.TestCase):
    def test_signed_disagreement(self):
        life = np.array([60., 60., 60., 60., 19., 19.])
        diff = np.array([-.05, 0., .017, .04, -.05, .017])
        initial = np.full_like(life, 40.)
        tuned = np.full_like(life, 50.)
        y = drift._thermal_blend(life, diff, tuned, initial, .75)
        self.assertEqual(y[0], 40.)
        self.assertEqual(y[1], 60.)
        self.assertTrue(40. < y[2] < 52.5)
        self.assertEqual(y[3], 52.5)
        np.testing.assert_array_equal(y[-2:], life[-2:])
        high = drift._thermal_blend(life, diff, tuned, life+8., .75)
        self.assertEqual(high[0], 60.)
        self.assertTrue(np.all(high >= y))

    def fitted(self, errors):
        model = SimpleNamespace(meta=dict(profile="C", signal_v5=dict(max_rul=80.)))
        n = len(errors)
        x = np.column_stack([np.full(n, 45.), np.zeros(n)])
        data = TrainingSplit(projected=True, x=x, y=45+np.array(errors),
                             new=np.ones(n, bool), sha256="unit")
        child = drift.fit(model, data, drift.ADAPT["C"]["A7"])
        self.assertNotIn("local", model.meta["signal_v5"])
        return child.meta

    def test_only_supported_overestimation_extends_limit(self):
        for errors, delta in (([-20]*3, -5), ([-20]*4, -10), ([-20]*3+[2], -10),
                              ([-30, -30, 1, 1], -5), ([20]*4, 5)):
            meta = self.fitted(errors)
            value = drift.corrected(meta, np.array([[45., 0.]]))[0]
            self.assertAlmostEqual(value, 45+delta)

    def test_end_of_life_and_unrelated_signatures(self):
        meta = self.fitted([-20]*4)
        x = np.array([[0., 0.], [9., 0.], [20., 0.], [29., 0.], [45., .3]])
        y = drift.corrected(meta, x)
        self.assertTrue(np.all(y <= x[:, 0]))
        self.assertTrue(np.all(x[:, 0]-y <= np.array([0, 2.5, 5, 7.5, 1e-10])))


if __name__ == "__main__":
    unittest.main()
