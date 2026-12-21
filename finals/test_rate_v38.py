"""C rate posterior must only affect the temporary first-release prediction."""
from copy import deepcopy
import json
from unittest import TestCase, main
from unittest.mock import patch

import test_renew_v36 as fixture
from test_v30 import state, np
import rate_v38 as rate
import renew_v36 as arrival


class Rate(TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Arrival.setUpClass()
        cls.arrival = fixture.Arrival()
        cls.seed = cls.arrival.model
        cls.spec = rate.SPECS["A15"]

    def test_posterior_and_clock(self):
        t = self.arrival.release()
        with self.assertRaises(ValueError):
            rate.prepare(self.seed, deepcopy(self.seed), dict(t), self.spec)
        saved = deepcopy(self.seed.meta)
        child = state.fit(self.seed, t, self.spec)
        h = child.meta["signal_v5"]
        info = h["renewal"]
        json.dumps(info, allow_nan=False)
        self.assertEqual(h["renew_method"], "rate")
        self.assertEqual(info["kind"], "rate")
        self.assertGreater(info["rate_sd"], 0.)
        self.assertLess(max(info["rul"]), min(t["y"]))
        self.assertLessEqual(len(info["rul"]), 320)
        other = state.fit(self.seed, t, arrival.SPECS["A14"])
        self.assertEqual(other.meta["signal_v5"]["posterior"], h["posterior"])
        self.assertEqual(self.seed.meta, saved)
        with self.assertRaises(ValueError):
            state.fit(child, self.arrival.release("next"), self.spec)
        nxt = state.fit(child, self.arrival.release("next"), state.ADAPT["A1"])
        self.assertNotIn("renewal", nxt.meta["signal_v5"])

    def test_row_local_and_train_only(self):
        t = self.arrival.release()
        t["new"][0] = False
        h = state.fit(self.seed, t, self.spec).meta["signal_v5"]
        t["x"][0, 1] += 100.
        t["y"][0] += 20.
        same = state.fit(self.seed, t, self.spec).meta["signal_v5"]
        self.assertEqual(same["renewal"], h["renewal"])
        p = self.arrival.p.copy()
        p[-1, 6] = 0.
        base = np.full(len(p), 22.)
        pred = rate.predict(h, p, base)
        self.assertEqual(pred[-1], base[-1])
        self.assertTrue(np.any(pred != base))
        self.assertTrue(np.all(abs(pred-base) <= p[:, 3]+1.e-8))
        single = [rate.predict(h, row[None], b)[0] for row, b in zip(p[::-1], base[::-1])]
        np.testing.assert_allclose(single, pred[::-1], atol=1.e-10, rtol=0.)

    def test_validation_veto(self):
        t = self.arrival.release()
        child = state.fit(self.seed, t, self.spec)
        h = child.meta["signal_v5"]
        stats = dict(rmse=1., historic_rmse=1., fresh_rmse=.5, worst_loss=1.1)

        def durable(*_):
            self.assertNotIn("renewal", h)
            return stats, dict(passed=True, validation=True)

        with patch("drift.score_projection", return_value=dict(stats, worst_loss=3.)):
            val = {"x": self.arrival.p}
            _, verdict = rate.review(self.seed, child, t, stats, val, durable)
        self.assertEqual(verdict["rate"]["reason"], "readout_rejected")
        self.assertNotIn("renewal", h)


if __name__ == "__main__":
    main()
