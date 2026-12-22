"""Only new training labels determine the direction of the first C forecast."""
from copy import deepcopy
from unittest import TestCase, main

import test_local_v43 as fixture
from test_v34 import np
import update_v39 as update


class Trend(TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.LocalDistance.setUpClass()
        cls.case = fixture.LocalDistance()

    def test_motion_reweights_a_plausible_match(self):
        x, h = self.case.fit(err=0.)
        info = h["renewal"]
        self.assertEqual(len(info["trend45"]), 3)
        # Synthesize a clean, increasing dynamic wear coordinate.
        info["trend45"] = [[0., 0., 0.], [1., 1., 1.], [0., .5, 0.]]
        p = np.repeat(x[:1], 3, axis=0)
        p[:, 4] = .9
        p[:, 32] = [-2., 0., 2.]
        h["typical"] = info["lifetime"]-4.*info["period"]
        before = deepcopy(info)
        target, support = update.forecast(h, p, info)
        legacy = deepcopy(info)
        del legacy["trend45"]
        old_target, old_support = update.forecast(h, p, legacy)
        np.testing.assert_allclose(target, old_target)
        self.assertAlmostEqual(support[0], old_support[0])
        self.assertAlmostEqual(support[1], old_support[1])
        self.assertGreater(support[2], old_support[2])
        self.assertTrue(np.all((support >= 0.) & (support <= 1.)))
        for i in range(3):
            one = update.forecast(h, p[i:i+1], info)
            np.testing.assert_allclose(np.asarray(one)[:, 0], [target[i], support[i]])
        self.assertEqual(before, info)

    def test_novelty_increment_has_bounded_signed_effect(self):
        x, h = self.case.fit(err=0.)
        info = h["renewal"]
        p = np.repeat(x[:1], 3, axis=0)
        p[:, 8] = [0., .5, 1.]
        h["max_rul"] = 150.
        h["typical"] = info["lifetime"] - 4.*info["period"]
        legacy = deepcopy(info)
        del legacy["trend45"]
        old = update.forecast(h, p, legacy)[0]
        new = update.forecast(h, p, info)[0]
        np.testing.assert_allclose(new-old, [2., 1., 0.])
        h["typical"] = info["lifetime"]
        shorter = update.forecast(h, p, info)[0]
        np.testing.assert_allclose(shorter-old, [-2., -2., -2.])

    def test_hot_reversal_and_audit_are_local(self):
        x, h = self.case.fit(err=0.)
        info = h["renewal"]
        info["heat"] = 3.
        info["events"]["vote"] = -.6
        info["trend45"] = [[0., 0., 0.], [1., 1., 1.], [0., .5, 0.]]
        p = np.repeat(x[:1], 3, axis=0)
        p[:, 4] = .9
        p[:, 7] = 3.
        p[:, 32] = [-2., 0., 2.]
        before = deepcopy(h)
        target, support = update.forecast(h, p, info)
        self.assertEqual(support[0], 0.)
        self.assertGreater(support[2], support[1])
        legacy = {k: v for k, v in info.items() if k != "trend45"}
        np.testing.assert_allclose(target, update.forecast(h, p, legacy)[0])
        audit = update.compare_readout(h, p, np.array([70., 65., 60.]))
        self.assertEqual(audit["n"], 3)
        self.assertGreater(audit["changed"], 0)
        self.assertEqual(before, h)

    def test_overlay_uses_original_support_at_selection_and_serving(self):
        import test_overlay_v40 as overlay
        overlay.Overlay.setUpClass()
        scenario = overlay.Overlay()
        train = scenario.release()
        train["x"][:, [6, 8, 9]] = [1., .75, 0.]
        cold = fixture.state.fit(scenario.clock, train, update.SPECS["A15"])
        self.assertIn("trend45", cold.meta["signal_v5"]["renewal"])
        child, verdict = scenario.veto(train, 4.)
        self.assertTrue(verdict["rate"]["overlay"])
        self.assertFalse(verdict["rate"]["trend_active"])
        self.assertNotIn("trend45", child.meta["signal_v5"]["renewal"])

    def test_unshifted_route_unchanged(self):
        _, h = self.case.fit(transfer=0.)
        self.assertNotIn("trend45", h["renewal"])

    def test_fitted_direction_with_constant_channel(self):
        x, h = self.case.fit(err=0.)
        pivot, sd, weights = np.asarray(h["renewal"]["trend45"])
        t = np.array([75., 71., 69., 68.])
        z = (x[:, [1, 32, 17]]-pivot)/sd
        corr = (t.mean()-t)@z/(len(t)*t.std())
        np.testing.assert_allclose(weights, corr/(1.+corr@corr))
        self.assertEqual(weights[0], 0.)
        self.assertTrue(np.all(np.isfinite(z)))


if __name__ == "__main__":
    main()
