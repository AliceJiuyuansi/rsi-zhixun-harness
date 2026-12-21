"""Discrete sampling, audit consistency and isolation of the first C readout."""
from copy import deepcopy
from itertools import combinations
import json
from unittest import TestCase, main
from unittest.mock import patch

import test_renew_v36 as fixture
from test_v30 import np, state
import update_v39 as update
import renew_v36 as arrival


class Update(TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Arrival.setUpClass()
        cls.case = fixture.Arrival()
        cls.seed = cls.case.model
        cls.spec = update.SPECS["A15"]

    def test_sampling_law(self):
        for n, k, width in ((2, 2, 5), (5, 2, 1), (9, 4, 3), (10, 8, 5)):
            counts = np.zeros(n)
            for subset in combinations(range(n), k):
                counts[list(subset[:width])] += 1.
            np.testing.assert_allclose(update._interval(n, k, width), counts/counts.sum())

    def test_prediction_matches_audit(self):
        t = self.case.release()
        t["y"] = np.array([70., 67., 63., 58.])
        parent = deepcopy(self.seed.meta)
        candidate = state.fit(self.seed, t, self.spec)
        h = candidate.meta["signal_v5"]
        info = h["renewal"]
        self.assertIn("events", info)
        self.assertEqual(len(info["mean"]), 58)
        self.assertLess(max(info["rul"]), t["y"].min())
        json.dumps(info, allow_nan=False)
        p = self.case.p.copy()
        p[:, 17] = np.linspace(-1., 1., len(p))
        p[-1, 6] = 0.
        target, support = update.forecast(h, p, info)
        self.assertEqual(support[-1], 0.)
        np.testing.assert_allclose(arrival.forecast(h, p, info), (target, support))
        base = np.full(len(p), 64.)
        expected = base+support*np.clip(target-base, -p[:, 3], p[:, 3])
        np.testing.assert_allclose(update.predict(h, p, base), expected, atol=1.e-10, rtol=0.)
        single = [update.predict(h, row[None], base[i:i+1])[0] for i, row in enumerate(p)]
        np.testing.assert_allclose(single, expected, atol=1.e-10, rtol=0.)
        self.assertEqual(self.seed.meta, parent)

    def test_fallback_and_next_release(self):
        t = self.case.release()
        t["y"] += .25
        other = state.fit(self.seed, t, self.spec)
        self.assertNotIn("events", other.meta["signal_v5"]["renewal"])
        t = self.case.release()
        candidate = state.fit(self.seed, t, self.spec)
        prior = state.fit(self.seed, t, arrival.SPECS["A14"])
        self.assertEqual(candidate.meta["signal_v5"]["posterior"], prior.meta["signal_v5"]["posterior"])
        successor = state.fit(candidate, self.case.release("successor"), state.ADAPT["A1"])
        self.assertNotIn("renewal", successor.meta["signal_v5"])

    def test_durable_veto_and_temporary_veto(self):
        t = self.case.release()
        stats = dict(rmse=1., historic_rmse=1., fresh_rmse=.5, worst_loss=1.1)
        for passed, loss, active in ((False, 1., False), (True, 4., False), (True, 1., True)):
            candidate = state.fit(self.seed, t, self.spec)
            clock = deepcopy(candidate.meta["signal_v5"]["posterior"])

            def durable(*_):
                self.assertNotIn("renewal", candidate.meta["signal_v5"])
                return stats, dict(passed=passed, validation=passed, reason="transfer")

            with patch("drift.score_projection", return_value=dict(stats, worst_loss=loss)):
                _, verdict = update.review(self.seed, candidate, t, stats, {"x": self.case.p}, durable)
            self.assertEqual(verdict["rate"]["active"], active)
            self.assertEqual("renewal" in candidate.meta["signal_v5"], active)
            self.assertEqual(candidate.meta["signal_v5"]["posterior"], clock)


if __name__ == "__main__":
    main()
