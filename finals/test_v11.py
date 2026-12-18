"""Train-only span estimation, local inference and audit checks."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).parent/"src"))
import adaptation
import drift
from evidence import TrainingSplit


class CohortTests(unittest.TestCase):
    def train(self, y, signature=0., level=65.):
        return TrainingSplit(projected=True, sha256="current", new=np.ones(len(y), bool),
                             x=np.column_stack((np.full(len(y), level), np.broadcast_to(signature, len(y)))),
                             y=np.asarray(y, dtype=float))

    def test_b_local_train_only(self):
        t = self.train(np.linspace(40, 50, 25))
        t["new"][-1] = False
        a, b = dict(max_rul=100.), dict(max_rul=100.)
        adaptation.calibrate("B", a, t, drift.ADAPT["B"]["A2"])
        t["y"][-1] = 100.
        adaptation.calibrate("B", b, t, drift.ADAPT["B"]["A2"])
        self.assertEqual(a, b)
        self.assertAlmostEqual(a["bank"][0]["mix"], .65)
        x = np.array([[65., 0.], [65., .8], [0., 0.]])
        out = adaptation.predict("B", a, x)
        self.assertTrue(35 < out[0] < 45)
        self.assertEqual(out[1], 65.)
        self.assertTrue(np.all((out >= 0) & (out <= 100)))
        for i in range(len(x)):
            np.testing.assert_allclose(out[i:i+1], adaptation.predict("B", a, x[i:i+1]))

    def test_b_skip_short_flat_or_mixed(self):
        for t in (self.train(range(10)), self.train([32]*24), self.train(range(32)),
                  self.train(np.linspace(40, 50, 24), [-.1, .1]*12)):
            h = dict(max_rul=100.)
            adaptation.calibrate("B", h, t, drift.ADAPT["B"]["A0"])
            self.assertNotIn("mix", h["bank"][0])

    def test_b_recovery_caps(self):
        a = dict(fresh_n=8, fresh_rmse=8., historic_rmse=10., rmse=10., worst_loss=14.)
        b = dict(a, rmse=10.04, fresh_rmse=6., bearing_forecast=True)
        self.assertTrue(drift.accept("B", a, b))
        for change in (dict(bearing_forecast=False), dict(historic_rmse=10.06),
                       dict(rmse=10.06), dict(worst_loss=14.1), dict(fresh_rmse=7.)):
            self.assertFalse(drift.accept("B", a, dict(b, **change)))

    def test_c_mixed_bias(self):
        for y, expected in (([63, 66, 67, 69], True), ([66, 67, 68, 69], False)):
            h = dict(max_rul=85., healthy_q98=80.)
            adaptation.calibrate("C", h, self.train(y), drift.ADAPT["C"]["A7"])
            self.assertEqual("forecast" in h["bank"][0], expected)

        h = dict(max_rul=85., healthy_q98=80.)
        adaptation.calibrate("C", h, self.train([53, 56, 57, 59], level=55.), drift.ADAPT["C"]["A7"])
        self.assertNotIn("forecast", h["bank"][0])

    def test_c_shift_only_with_clear_bias(self):
        for y, expected in (([52, 50, 49, 48], True), (range(42, 54), True), (range(55, 67), False),
                            ([70, 72, 50, 51, 50, 49, 48, 47], False)):
            h = dict(max_rul=85., healthy_q98=80.)
            adaptation.calibrate("C", h, self.train(y), drift.ADAPT["C"]["A0"])
            self.assertEqual("forecast" in h["bank"][0], expected)


if __name__ == "__main__":
    unittest.main()
