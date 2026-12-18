"""Check release-time C invariants without reading contest data."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).parent/"src"))
import adaptation
import drift
from evidence import TrainingSplit


class TestForecast(unittest.TestCase):
    def setUp(self):
        self.head = dict(max_rul=88., healthy_q98=80., transfer=9)
        self.x = np.tile([65., -.012], (4, 1))

    def train(self, y, x=None):
        return TrainingSplit(projected=True, sha256="new", x=self.x if x is None else x,
                             new=np.ones(4, bool), y=np.array(y, float))

    def test_single_flight_and_limits(self):
        x = np.array([[65., -.012], [55., -.012], [80., -.012], [65., -.06], [65., .03]])
        p = adaptation.predict("C", self.head, x)
        np.testing.assert_allclose(p, [75., 55., 80., 65., 65.])
        for i, row in enumerate(x):
            np.testing.assert_allclose(adaptation.predict("C", self.head, row[None]), p[i:i+1])
        self.assertEqual(adaptation.predict("C", dict(self.head, healthy_q98=68.), x)[0], 68.)

    def test_calibration_uses_unlifted_reference(self):
        t = self.train([62, 60, 58, 56])
        stats = adaptation.summary(self.head, t)
        self.assertEqual(stats["residual"], -6.)
        self.assertEqual(stats["span"], 6.)
        with self.assertRaises(ValueError):
            adaptation.summary(self.head, dict(t))
        adaptation.calibrate("C", self.head, t, drift.ADAPT["C"]["A7"])
        self.assertEqual(self.head["bank"][-1]["forecast"], 53.)
        p = adaptation.predict("C", self.head, np.array([[65., -.012], [65., .3], [0., -.012]]))
        self.assertTrue(53 <= p[0] < 60)
        np.testing.assert_allclose(p[1:], [65., 0.])

    def test_no_forecast_for_ambiguous_cohorts(self):
        for y in [[74, 72, 70, 68], [50]*4, [10, 20, 65, 78]]:
            head = self.head.copy()
            adaptation.calibrate("C", head, self.train(y), drift.ADAPT["C"]["A7"])
            self.assertNotIn("forecast", head["bank"][-1])
        for action in ("A0", "A7"):
            x = self.x.copy()
            x[:, 1] = [-.05, -.03, .03, .05]
            adaptation.calibrate("C", self.head, self.train([62, 60, 58, 56], x), drift.ADAPT["C"][action])
            self.assertNotIn("forecast", self.head["bank"][-1])

    def test_forecast_trade_requires_historical_protection(self):
        a = dict(fresh_n=1, historic_rmse=4., rmse=4., fresh_rmse=2., worst_loss=6.)
        b = dict(a, cohort_forecast=True, rmse=4.4, fresh_rmse=15., worst_loss=7.)
        self.assertTrue(drift.accept("C", a, b))
        for diff in (dict(cohort_forecast=False), dict(historic_rmse=4.15), dict(rmse=4.8),
                     dict(worst_loss=7.5), dict(fresh_rmse=17.)):
            self.assertFalse(drift.accept("C", a, dict(b, **diff)))


if __name__ == "__main__":
    unittest.main()
