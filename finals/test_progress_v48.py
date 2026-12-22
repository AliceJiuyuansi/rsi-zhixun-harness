"""Regression coverage for a release-relative wear gate and prior fallback."""
from copy import deepcopy
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

# Exercise the archived v49 readouts in this historical test process.
import sys
from pathlib import Path
import test_v13  # establishes the shared source directory
sys.path.insert(0, str(Path(__file__).parent/"variants/lora_ver49/src"))
import test_interval_v47 as fixture
from test_v34 import np, TrainingSplit, state
import update_v39 as update


class WearProgress(TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.IntervalClock.setUpClass()
        cls.case = fixture.IntervalClock()

    def test_fit_uses_pressure_adjusted_observations(self):
        _, h, x, _ = self.case.prepare()
        fit = h["renewal"]["progress48"]
        wear = x[:, 1]/max(.001, h["noise"])-.2*x[:, 17]
        self.assertAlmostEqual(fit["origin"], wear.mean())
        self.assertAlmostEqual(fit["scatter"], max(1., wear.std()))

    def test_progress_controls_reliance_and_audit(self):
        p, h, _, y = self.case.prepare()
        info = h["renewal"]
        h["typical"] = info["lifetime"]
        prev = {k: v for k, v in info.items() if k != "progress48"}
        fit = info["progress48"]
        p[:, 1] = (fit["origin"] + fit["scatter"]*np.array([-2.5, -1.5, .5]))*max(.001, h["noise"])
        before = deepcopy(info)
        old, weights = update.forecast(h, p, prev)
        new, actual = update.forecast(h, p, info)
        self.assertTrue((weights > 0).all())
        np.testing.assert_allclose(actual, np.array([0., .5, 1.])*np.sqrt(weights))
        self.assertLessEqual(np.max(np.abs(new-old)), 3.)
        np.testing.assert_allclose([new, actual], np.asarray(update.forecast(h, p[::-1], info))[:, ::-1])
        self.assertEqual(info, before)
        audit = update.compare_readout(h, p, y[:3])
        self.assertEqual(audit["component"], "progress48")
        self.assertGreater(audit["changed"], 0)

    def test_temperature_veto_is_independent_of_the_interval_head(self):
        _, _, x, y = self.case.prepare()
        x[:, 7] = 1.8
        train = TrainingSplit(x=x, y=y, projected=True, sha256="hot", new=np.ones(4, bool))
        with patch("device_state.predict", return_value=y):
            h = state.fit(self.case.case.model, train, update.SPECS["A15"]).meta["signal_v5"]
        self.assertIn("interval47", h["renewal"])
        self.assertNotIn("progress48", h["renewal"])


class ReferenceGate(TestCase):
    def trial(self, metrics):
        import renew_v36 as gate
        h = {"renewal": {"progress48": {}, "period": 2., "rate": .1,
                         "gain": 1., "lifetime": 60., "width": 1.}}
        child = SimpleNamespace(meta={"signal_v5": h})
        def score(*_):
            self.assertNotIn("renewal", h)
            return {"rmse": 1., "worst_loss": 1.}, {"passed": True, "validation": True}
        def read(head, x, base):
            return base+(2. if "progress48" in head["renewal"] else 1.)
        with patch("drift.corrected", return_value=np.zeros(1)), patch.object(
                gate, "predict", side_effect=read) as forecast, patch(
                "drift.score_projection", side_effect=metrics) as tested:
            result, verdict = gate.review(None, child, {}, {}, {"x": np.zeros((1, 1))}, score)
        return h, result, verdict["arrival"], forecast.call_count, tested

    def test_same_gain_fallback_and_no_extra_fit(self):
        good = {"rmse": 1., "worst_loss": 1.}
        bad = dict(good, worst_loss=2.)
        h, _, audit, calls, _ = self.trial([good])
        self.assertEqual(calls, 1)
        self.assertIn("progress48", h["renewal"])
        h, result, audit, calls, tests = self.trial([bad, good])
        self.assertTrue(audit["interval_retained"])
        self.assertNotIn("progress48", h["renewal"])
        self.assertEqual(result, good)
        self.assertEqual(h["renewal"]["gain"], 1.)
        self.assertEqual(calls, 2)
        np.testing.assert_array_equal(tests.call_args.args[2], [1.])

    def test_both_rejected_then_reduce_or_veto(self):
        good = {"rmse": 1., "worst_loss": 1.}
        bad = dict(good, rmse=2.)
        h, _, audit, calls, tests = self.trial([bad, bad, bad, good])
        self.assertEqual(calls, 2)
        self.assertEqual(h["renewal"]["gain"], .875)
        np.testing.assert_array_equal(tests.call_args.args[2], [.875])
        h, _, audit, calls, _ = self.trial([bad]*16)
        self.assertEqual(calls, 2)
        self.assertNotIn("renewal", h)
        self.assertEqual(audit["reason"], "readout_rejected")


if __name__ == "__main__":
    main()
