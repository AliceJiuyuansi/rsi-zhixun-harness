"""The weak-vote readout for C uses only labelled history and the query."""
from copy import deepcopy
from unittest import TestCase, main
from unittest.mock import patch

import test_local_v43 as fixture
from test_v34 import np, TrainingSplit, state
import update_v39 as update


class Cadence(TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.LocalDistance.setUpClass()
        cls.case = fixture.LocalDistance()

    def prepare(self):
        x, _ = self.case.fit(err=0.)
        x[:, 1] = np.linspace(.009, .017, 4)
        train = TrainingSplit(x=x, y=np.array([75., 71., 69., 68.]), projected=True,
                              sha256="cadence", new=np.ones(4, dtype=bool))
        with patch("device_state.predict", return_value=train["y"]):
            h = state.fit(self.case.model, train, update.SPECS["A15"]).meta["signal_v5"]
        info = h["renewal"]
        self.assertAlmostEqual(info["cadence46"], 68.-3.*info["period"])
        p = np.repeat(x[:1], 3, axis=0)
        p[:, 4] = .9
        p[:, 1] = (info["mean"][0]+np.array([-1., 1., 3.])*info["sd"][0]
                   + info["events"]["pressure"]*p[:, 17])*max(.001, h["noise"])
        h["typical"] = info["lifetime"]+2.*info["period"]
        h["max_rul"] = 150.
        info["heat"] = 0.
        return p, h, info

    def test_per_sample_wear_credit_and_bounds(self):
        p, h, info = self.prepare()
        v45 = {k: v for k, v in info.items() if k != "cadence46"}
        target, support = update.forecast(h, p, info)
        legacy, _ = update.forecast(h, p, v45)
        self.assertLessEqual(np.max(np.abs(target-legacy)), 3.+1.e-9)
        self.assertTrue(np.all((support >= 0.) & (support <= 1.)))
        fleet = dict(h, typical=info["lifetime"])
        baseline = update.forecast(fleet, p, info)[0]
        np.testing.assert_allclose(target-baseline, [2., 1., 0.], atol=1.e-8)

    def test_forward_wear_discounts_repeated_vote_shift(self):
        p, h, info = self.prepare()
        info["events"]["vote"] = .5
        p[:, 9] = .3
        p[:, 16] = p[:, 15]+info["events"]["lag"]
        h["typical"] = info["lifetime"]
        legacy = {k: v for k, v in info.items() if k != "cadence46"}
        old = update.forecast(h, p, legacy)[0]
        info["cadence46"] = old.mean()
        p[:, 33] = p[:, 7]+info["thermal44"]+info["phase_shift"]
        old = update.forecast(h, p, legacy)[0]
        offset = .25*(info["cadence46"]-old)
        delta = offset-np.array([0., 2., 2.])
        recent = np.clip(1.+(old-info["cadence46"])/info["period"], 0., 1.)
        expected = np.clip(np.where(delta > 0., delta*recent, delta), -3., 3.)
        new = update.forecast(h, p, info)[0]
        np.testing.assert_allclose(new-old, expected, atol=1.e-8)
        audit = update.compare_readout(h, p, old)
        self.assertEqual(audit["component"], "cadence46")

    def test_stale_readout_stops_adding_life(self):
        p, h, info = self.prepare()
        legacy = {k: v for k, v in info.items() if k != "cadence46"}
        target = update.forecast(h, p, legacy)[0]
        info["cadence46"] = float(target.max()+2.*info["period"])
        p[:, 33] = p[:, 7]+info["thermal44"]+info["phase_shift"]
        legacy = {k: v for k, v in info.items() if k != "cadence46"}
        stale = update.forecast(h, p, legacy)[0]
        self.assertTrue((info["cadence46"]-stale > info["period"]).all())
        np.testing.assert_allclose(update.forecast(h, p, info)[0], stale)

    def test_no_batch_dependence_or_mutation(self):
        p, h, info = self.prepare()
        before = deepcopy(info)
        out = np.array(update.forecast(h, p, info))
        for i in range(len(p)):
            one = np.array(update.forecast(h, p[i:i+1], info))
            np.testing.assert_allclose(one[:, 0], out[:, i])
        np.testing.assert_allclose(out[:, ::-1], update.forecast(h, p[::-1], info))
        self.assertEqual(info, before)

    def test_hot_and_pooled_releases_keep_the_original_readout(self):
        for n, heat in [(4, 3.), (8, 0.)]:
            x, _ = self.case.fit(err=0.)
            x = np.tile(x, (n//4, 1))
            x[:, 1] = np.linspace(.009, .017, n)
            x[:, 7] = heat
            train = TrainingSplit(x=x, y=75.-np.arange(n), projected=True,
                                  sha256="protected", new=np.ones(n, dtype=bool))
            with patch("device_state.predict", return_value=train["y"]):
                h = state.fit(self.case.model, train, update.SPECS["A15"]).meta["signal_v5"]
            self.assertIn("trend45", h["renewal"])
            self.assertNotIn("cadence46", h["renewal"])

    def test_excludes_static_routes_and_vetoed_trends(self):
        _, old = self.case.fit(err=0.)
        self.assertNotIn("cadence46", old["renewal"])
        p, h, info = self.prepare()
        del info["trend45"]
        overlay = update.forecast(h, p, info)
        del info["cadence46"]
        np.testing.assert_array_equal(overlay, update.forecast(h, p, info))


if __name__ == "__main__":
    main()
