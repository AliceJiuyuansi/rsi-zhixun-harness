"""Regression checks for cross-fitted transfer and signed engine calibration."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).parent/"src"))
import adaptation
import drift
from evidence import TrainingSplit
import selector


def head():
    return dict(max_rul=90., healthy_q98=80., consensus=True, revision=13, signed=True, gradual=True)


def rows(y, center=-.012):
    return TrainingSplit(projected=True, sha256="training", x=np.tile([65., center, 58.], (len(y), 1)),
                         y=np.asarray(y, float), new=np.ones(len(y), bool))


class TestV13(unittest.TestCase):
    def update(self, h, t):
        adaptation.calibrate("C", h, t, drift.ADAPT["C"]["A7"])
        return h["bank"][-1]

    def test_fit_boundary_and_current_parent(self):
        h = head()
        t = rows([60, 57, 54, 51, 23])
        t["new"][-1] = False
        self.assertRaises(ValueError, adaptation.current_error, h, dict(t))
        self.assertAlmostEqual(adaptation.summary(h, t)["residual"], -9.5)
        self.assertEqual(adaptation.current_error(h, t), (-2.5, .75))
        one = self.update(h, t)
        self.assertAlmostEqual(one["signed"], -2.5*4/6)
        self.assertEqual(one["fade"], .5)
        self.assertNotIn("downstream", one)
        first = deepcopy(h)
        t["y"][-1] = 99
        other = head()
        self.update(other, t)
        self.assertEqual(other, first)
        residual = np.median(t["y"][:-1]-adaptation.predict("C", h, t["x"][:-1]))
        next_local = self.update(h, t)
        self.assertAlmostEqual(next_local["current_error"], residual)
        self.assertAlmostEqual(next_local["fade"], 1/3)
        self.assertLess(next_local["mix_residual"], one["mix_residual"])

    def test_two_sided_and_local(self):
        for truth, sign in [([60, 57, 54, 51], -1), ([89, 86, 83, 80], 1)]:
            h = head()
            local = self.update(h, rows(truth))
            self.assertGreater(sign*local["signed"], 0)
            self.assertLessEqual(abs(local["signed"]), 9.)
            core = deepcopy(h)
            core["bank"][-1].pop("fade")
            x = np.array([[65., -.018, 58.], [65., -.006, 58.], [19., -.012, 17.], [65., .30, 58.]])
            y = adaptation.predict("C", h, x)
            d = y-adaptation.predict("C", core, x)
            self.assertTrue(np.all(sign*d[:2] > 0))
            np.testing.assert_allclose(d[2:], 0.)
            np.testing.assert_allclose(y, [adaptation.predict("C", h, r[None])[0] for r in x])
            self.assertTrue(np.all((0 <= y) & (y <= 90)))

    def test_positive_residual_can_still_forecast_wear(self):
        h = head()
        local = self.update(h, rows([85, 82, 79, 76]))
        self.assertGreater(local["signed"], 0)
        x = np.array([[65., -.012, 58.]])
        adjusted = adaptation.predict("C", h, x)
        neutral = deepcopy(h)
        neutral["bank"][-1]["signed"] = 0.
        self.assertGreater(adjusted[0], adaptation.predict("C", neutral, x)[0])
        # A positive error term does not cancel a full batch of degradation.
        self.assertLess(adjusted[0], 70.)

    def test_unsupported_batches_stay_on_original_path(self):
        for t in [rows([60, 60, 60, 60]), rows([60, 59, 58]), rows([80, 65, 50, 35])]:
            self.assertNotIn("signed", self.update(head(), t))
        self.assertIsNone(adaptation.fit_transfer(None, None, np.arange(30), {}))

    def test_error_visible_and_only_legal_options(self):
        obs = dict(task="C", signal="update", choices=drift.ADAPT["C"],
                   parent_error=[2.126, .25], train_error=[-5., .75])
        msg = selector.transfer_messages(obs)[-1]["content"]
        self.assertIn('"父模型真减估,高估率":[2.13,0.25]', msg)
        self.assertIn('"参考真减估,高估率":[-5.0,0.75]', msg)


if __name__ == "__main__":
    unittest.main()
