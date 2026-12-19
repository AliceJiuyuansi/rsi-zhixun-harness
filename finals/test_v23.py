"""C-only cold readout, release evidence, review and reversion."""
from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

from test_v13 import np, TrainingSplit
import adaptation
import cohort
import drift
import trajectory


class LifeScale(TestCase):
    def setUp(self):
        self.head = dict(transfer=9, max_rul=90., cold_readout=True,
                         trajectories=3, cohort={"mean": 75., "sd": 10., "coef": [0., 0.], "gain": 2.},
                         fleet={"curves": {"spans": [65., 75., 85.], "length": 75.}})
        self.x = np.tile([64., -.02, 66., 67., 60., 68., 78., 69.], (5, 1))
        self.spec = dict(method="envelope", strength=.9)
        self.data = TrainingSplit(x=self.x, y=np.array([80., 54., 53., 52., 51.]),
                                  new=np.arange(5) > 0, projected=True, sha256="new")

    def scale(self):
        return cohort.fit_scale(self.head, self.data, self.spec)

    def test_train_only(self):
        with self.assertRaises(ValueError):
            cohort.fit_scale(self.head, dict(self.data), self.spec)
        with self.assertRaises(ValueError):
            cohort.fit_health(self.head, self.data, None)
        fit = self.scale()
        self.assertEqual(fit["n"], 4)
        self.assertLess(fit["loo_mae"][1], fit["loo_mae"][0])
        self.data["y"][0] = 0.
        self.assertEqual(fit, self.scale())
        self.data["new"][1] = False
        self.assertIsNone(self.scale())
        self.data["new"][:] = True
        self.data["y"][:] = [70., 71., 72., 69., 35.]
        self.assertIsNone(self.scale())
        self.data["y"][:] = [63., 62., 61., 60., 59.]
        self.assertIsNotNone(self.scale())
        self.spec["method"] = "shift"
        self.assertIsNone(self.scale())

    def test_same_deployment_and_prompt(self):
        h = self.head
        h["scale_readout"] = self.scale()
        x = self.x
        view = SimpleNamespace(meta={"profile": "C", "signal_v5": h})
        out = drift.corrected(view.meta, x)
        self.assertTrue(np.all(out < x[:, -1]))
        self.assertTrue(np.all(out >= .7*x[:, -1]))
        np.testing.assert_array_equal(adaptation.predict("C", h, x), out)
        self.assertAlmostEqual(adaptation.current_error(h, self.data)[0],
                               np.median(self.data["y"][1:]-out[1:]))
        self.assertNotIn("scale_readout", trajectory._core(view).meta["signal_v5"])
        self.assertNotIn("scale_readout", drift._persistent(view).meta["signal_v5"])
        np.testing.assert_array_equal(trajectory.read(h, x, persistent=True), x[:, 3])
        np.testing.assert_array_equal(cohort.apply_scale(h, x, out-10.), out-10.)
        off = x.copy()
        off[:, 0] -= 40.
        np.testing.assert_array_equal(cohort.apply_scale(h, off, x[:, 3]), x[:, 3])
        h["scale_readout"].update(column=0, anchor=20., ratio=.7)
        off[:, 0] = 20.
        np.testing.assert_allclose(cohort.apply_scale(h, off, x[:, -1]), .7*x[:, -1])

    def test_no_leak_to_next_fit(self):
        self.head["scale_readout"] = self.scale()
        parent = SimpleNamespace(meta={"profile": "C", "signal_v5": self.head})
        def check(task, h, split, spec):
            self.assertNotIn("scale_readout", h)
        with patch("adaptation.calibrate", side_effect=check):
            child = drift._fit(parent, self.data, drift.ADAPT["C"]["A0"])
        self.assertNotIn("scale_readout", child.meta["signal_v5"])
        self.assertIn("scale_readout", self.head)

    def test_independent_approval(self):
        parent = SimpleNamespace(meta={"profile": "C", "signal_v5": self.head})
        child = deepcopy(parent)
        child.meta["signal_v5"].update(bank=[{"gain": .7}], scale_readout=self.scale())
        baseline = dict(rmse=5., worst_loss=8., historic_rmse=5., fresh_rmse=12., fresh_n=1)
        improved = dict(baseline, fresh_rmse=6., rmse=4.8)
        fail = dict(passed=False, validation=False, reason="validation")
        original = deepcopy(child)
        with patch("drift.select_update", return_value=(baseline, fail)), \
             patch("drift.measure", return_value=improved), patch("drift.forward_review") as f:
            f.return_value = dict(passed=False, reason="failed", risk="double_wear")
            _, report = cohort.review_scale(parent, child, self.data, baseline, {})
            self.assertFalse(report["passed"])
            self.assertNotIn("scale_readout", child.meta["signal_v5"])
            self.assertIn("double_wear", report["scale_rejected"])
            f.return_value = dict(passed=True, reason="pass")
            _, report = cohort.review_scale(parent, original, self.data, baseline, {})
            self.assertTrue(report["retained_core"])
            self.assertNotIn("bank", original.meta["signal_v5"])
            self.assertIn("scale_readout", original.meta["signal_v5"])
            self.assertNotIn("scale_readout", self.head)

    def test_single_flight(self):
        x = np.ones((5, 151))
        x[0, 46:81] = 0.
        t = np.column_stack([np.zeros(5), np.arange(5)])
        p, w, c = self.x[:, 0], self.x[:, 2], self.x[:, -1]
        curves = self.x[:, 4:-1]
        def predict(i):
            return cohort.cold_estimate(self.head, x[i], t[i], p[i], w[i], curves[i], c[i], p[i])
        with patch("cold_start._gas", side_effect=lambda h, a: np.zeros((len(a), 9))):
            y = predict(slice(None))
            self.assertEqual(y[0], c[0])
            self.assertTrue(np.isfinite(y).all())
            for i in range(len(x)):
                np.testing.assert_allclose(y[i], predict(slice(i, i+1)))
            self.head["cohort"]["sd"] = 0.
            np.testing.assert_array_equal(predict(slice(None)), c)


if __name__ == "__main__":
    main()
