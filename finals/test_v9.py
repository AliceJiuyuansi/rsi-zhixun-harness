"""Regression tests for the separated anchor, calibration and decision layers."""
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).parent/"src"))
import adaptation
import drift
import selector
import signals
from evidence import TrainingSplit


class Architecture(unittest.TestCase):
    def training(self, p, y):
        return TrainingSplit(projected=True, sha256="new", new=np.ones(4, bool),
                             x=np.tile([float(p), 0.], (4, 1)), y=np.full(4, float(y)))

    def test_spectrum_is_per_sample(self):
        x = np.random.default_rng(42).normal(size=(3, 96))
        shift = np.r_[np.full(64, 2.), np.full(32, 4.)]*np.log(2)
        head = dict(relative_spectrum=True)
        np.testing.assert_allclose(signals.design(x, "A", head)[:1],
                                   signals.design(x[:1]+shift, "A", head), atol=1e-12)

    def test_forward_bias_survives_repeated_refits(self):
        head = dict(transfer=9, forward_half=20., max_rul=200.)
        parent = SimpleNamespace(meta=dict(profile="B", signal_v5=head))
        t = self.training(120, 90)
        with self.assertRaises(ValueError):
            adaptation.summary(head, dict(t))
        for _ in range(2):
            parent = drift.fit(parent, t, drift.ADAPT["B"]["A2"])
            p = drift.corrected(parent.meta, np.array([[120., 0.], [120., 8.]]))
            np.testing.assert_allclose(p, [91., 100.])
        self.assertNotIn("bank", head)

    def test_envelope_bounded_and_local(self):
        head = dict(transfer=9, max_rul=90.)
        t = self.training(60, 60)
        for _ in range(6):
            adaptation.calibrate("C", head, t, drift.ADAPT["C"]["A7"])
        self.assertEqual(len(head["bank"]), 4)
        x = np.array([[0., 0.], [60., 0.], [80., 0.], [80., 1.]])
        p = adaptation.predict("C", head, x)
        self.assertAlmostEqual(p[0], 0.)
        self.assertAlmostEqual(p[1], 60.)
        self.assertTrue(70 <= p[2] < 80)
        self.assertAlmostEqual(p[3], 80.)
        adaptation.calibrate("C", head, self.training(60, 75), drift.ADAPT["C"]["A7"])
        self.assertNotIn("upper", head["bank"][-1])

    def test_small_slice_guard(self):
        a = dict(fresh_n=1, historic_rmse=10., rmse=10., fresh_rmse=8., worst_loss=15.)
        b = dict(a, rmse=10.1)
        self.assertTrue(drift.accept("C", a, b))
        for change in (dict(historic_rmse=10.5), dict(rmse=11.), dict(fresh_rmse=26.), dict(worst_loss=17.)):
            self.assertFalse(drift.accept("C", a, dict(b, **change)))
        self.assertFalse(drift.accept("C", a, a))

    def test_large_slice_guard(self):
        a = dict(fresh_n=12, historic_rmse=10., rmse=10., fresh_rmse=6., worst_loss=15.)
        b = dict(a, rmse=10.005, fresh_rmse=4.)
        self.assertTrue(drift.accept("B", a, b))
        self.assertFalse(drift.accept("B", a, dict(b, rmse=10.02)))
        self.assertFalse(drift.accept("B", a, dict(b, fresh_rmse=5.)))

    def test_only_named_choices_permitted(self):
        obs = dict(task="C", signal="update", choices=drift.ADAPT["C"])
        for label, action, invalid in [("shift", "A0", False), ("envelope", "A7", False),
                                        ("A7", "A0", True), ("fusion", "A0", True)]:
            calls = []
            reply = SimpleNamespace(text=selector.dump(dict(choice=label)), call_id="unit", response={})
            rnd = SimpleNamespace(max_output_tokens=40, model=lambda *a, **kw: reply)
            key, why = selector.choose(rnd, obs, calls)
            self.assertEqual(key, action)
            self.assertEqual(bool(why), invalid)
            self.assertEqual(calls[0]["mapping"], {"shift": "A0", "envelope": "A7"})


if __name__ == "__main__":
    unittest.main()
