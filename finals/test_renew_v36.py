"""The first-release arrival estimator must be reversible and row-local."""
from copy import deepcopy
from unittest import TestCase, main
from unittest.mock import patch

import test_v33 as fixture
from test_v30 import state, np, TrainingSplit
import renew_v36 as arrival


class Arrival(TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Innovation.setUpClass()
        cls.model = fixture.Innovation.model
        cls.p = fixture.Innovation.p.copy()
        cls.p[:, 1] = .001
        cls.p[:, 2] = cls.p[:, 7] = 0.
        cls.p[:, 3] = 6.
        cls.p[:, 4] = .86
        cls.p[:, 8] = 0.

    def release(self, name="first"):
        return TrainingSplit(x=self.p[:4].copy(), y=np.arange(20., 16., -1.),
                             new=np.ones(4, bool), sha256=name, projected=True)

    def test_lifetime_is_fitted_only_to_new_training_rows(self):
        t, spec = self.release(), arrival.SPECS["A14"]
        old = deepcopy(self.model.meta)
        with self.assertRaises(ValueError):
            arrival.prepare(self.model, self.model, dict(t), spec)
        child = state.fit(self.model, t, spec)
        h = child.meta["signal_v5"]
        info = h["renewal"]
        self.assertEqual(h["renew_method"], "arrival")
        self.assertAlmostEqual(info["period"], 1.)
        self.assertAlmostEqual(info["lifetime"], 21.)
        self.assertLess(max(info["rul"]), min(t["y"]))
        self.assertLessEqual(len(info["mean"]), 64)
        with self.assertRaises(ValueError):
            state.fit(child, self.release("second"), spec)
        successor = state.fit(child, self.release("second"), state.ADAPT["A1"])
        self.assertNotIn("renewal", successor.meta["signal_v5"])
        self.assertEqual(self.model.meta, old)

    def test_row_order_and_radius(self):
        child = state.fit(self.model, self.release(), arrival.SPECS["A14"])
        h = child.meta["signal_v5"]
        p = self.p.copy()
        p[3:, 4] = .2
        p[-1, 6] = 0.
        base = np.full(len(p), 22.)
        out = arrival.predict(h, p, base)
        self.assertTrue(np.isfinite(out).all())
        self.assertTrue(np.any(out != base))
        self.assertTrue(np.all(np.abs(out-base) <= p[:, 3]+1.e-8))
        np.testing.assert_array_equal(out[3:], base[3:])
        scalar = np.array([arrival.predict(h, row[None], b)[0]
                           for row, b in zip(p[::-1], base[::-1])])
        np.testing.assert_allclose(out, scalar[::-1], rtol=0., atol=1.e-10)

    def test_rejection_diagnostics_and_no_state_contamination(self):
        t = self.release()
        child = state.fit(self.model, t, arrival.SPECS["A14"])
        h = child.meta["signal_v5"]
        clock = deepcopy(h["posterior"])
        metrics = dict(rmse=1., historic_rmse=1., fresh_rmse=.5, worst_loss=1.1)
        def durable(*_):
            self.assertNotIn("renewal", h)
            return metrics, dict(passed=True, validation=True)
        bad = dict(metrics, worst_loss=3.)
        with patch("drift.score_projection", return_value=bad):
            after, verdict = arrival.review(self.model, child, t, metrics, {"x": self.p}, durable)
        audit = verdict["arrival"]
        self.assertEqual(audit["reason"], "readout_rejected")
        self.assertEqual(after, metrics)
        self.assertTrue(all(x["rejected"] == ["worst_loss"] for x in audit["trials"]))
        self.assertNotIn("renewal", h)
        self.assertEqual(h["posterior"], clock)

    def test_readout_does_not_require_prior_temporary(self):
        t = self.release()
        child = state.fit(self.model, t, arrival.SPECS["A14"])
        metrics = dict(rmse=1., historic_rmse=1., fresh_rmse=.5, worst_loss=1.1)
        def durable(*_):
            return metrics, dict(passed=True, validation=True, temporary=False)
        bad = dict(metrics, fresh_rmse=100.)
        # The original four-step schedule and R7's eight-step schedule
        # have different second gains. Check both exactly.
        from pathlib import Path
        from runpy import run_path
        archived = Path(__file__).parent/"variants/lora_ver37/src/renew_v36.py"
        for review, expected in ((run_path(str(archived))["review"], .75),
                                 (arrival.review, .875)):
            candidate = deepcopy(child)
            with patch("drift.score_projection", side_effect=[bad, metrics]):
                _, verdict = review(self.model, candidate, t, metrics, {"x": self.p}, durable)
            audit = verdict["arrival"]
            self.assertEqual(audit["trials"][0]["rejected"], ["fresh_rmse"])
            self.assertEqual(audit["reason"], "accepted")
            self.assertEqual(candidate.meta["signal_v5"]["renewal"]["gain"], expected)


if __name__ == "__main__":
    main()
