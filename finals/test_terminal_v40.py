"""Training-only high-wear sufficient statistics and optional C readout."""
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

from test_v29 import drift, np, state
import terminal_v40 as terminal


class Terminal(TestCase):
    def setUp(self):
        self.h = dict(response38={}, life=dict(end=0.), posterior=True, kappa=4.,
                      clock=80., seen=8, noise=.007)
        self.y = np.arange(23., 7., -2.)
        self.p = np.zeros((len(self.y), 20))
        self.p[:, 1] = np.exp(-.05*self.y)
        self.p[:, 6] = 1.
        self.p[:, 7] = np.arange(len(self.y))
        terminal.accumulate(self.h, self.p, self.y)
        self.info = terminal.parameters(self.h)
        self.child = SimpleNamespace(meta=dict(signal_v5=self.h))

    def test_incremental_stats_and_training_support(self):
        split = self.h.copy()
        split.pop("end_stats")
        terminal.accumulate(split, self.p[:4], self.y[:4])
        terminal.accumulate(split, self.p[4:], self.y[4:])
        np.testing.assert_allclose(split["end_stats"]["eq"], self.h["end_stats"]["eq"])
        self.assertEqual(split["end_stats"]["heat"], self.h["end_stats"]["heat"])
        self.assertIsNone(terminal.parameters(dict(split, seen=3)))
        self.assertIsNone(terminal.parameters(dict(split, limit_only=True)))
        self.assertIsNone(terminal.parameters(dict(split, types=True)))
        self.assertIsNone(terminal.parameters(dict(split, noise=.5)))
        legacy = dict(life={})
        terminal.accumulate(legacy, self.p, self.y)
        self.assertNotIn("end_stats", legacy)

    def test_finite_bounds_mask_and_no_query_state(self):
        p = self.p.copy()
        p[:2, 1] = [-.01, .05]
        p[2, 6] = 0.
        base = self.y+5.
        pred = terminal.apply(self.info, p, base)
        np.testing.assert_array_equal(pred[:3], base[:3])
        self.assertGreater(np.max(abs(pred-base)), 1.)
        self.assertLessEqual(np.max(abs(pred-base)), 3.)
        np.testing.assert_allclose(pred, [terminal.apply(self.info, x[None], y[None])[0]
                                          for x, y in zip(p, base)])
        np.testing.assert_array_equal(pred[::-1], terminal.apply(self.info, p[::-1], base[::-1]))

    def test_expiry_without_history_loss(self):
        self.h["terminal"] = self.info
        ref = state.durable(self.child).meta["signal_v5"]
        self.assertNotIn("terminal", ref)
        self.assertIn("terminal", self.h)
        self.assertEqual(ref["end_stats"], self.h["end_stats"])

    def test_no_approval_override_and_no_validation_fit(self):
        val = dict(x=self.p, projected=True)
        verdict = dict(passed=True, validation=True)
        prior = dict(rmse=1., worst_loss=1., fresh_rmse=1., historic_rmse=1.)
        for bad, data in [(dict(verdict, passed=False), val),
                          (dict(verdict, validation=False), val), (verdict, {})]:
            self.assertEqual(terminal.select(self.child, data, prior, bad, prior), (prior, bad))
            self.assertNotIn("terminal", self.h)
        with patch.object(drift, "corrected", return_value=self.y+2.), \
             patch.object(drift, "score_projection", return_value=dict(prior, historic_rmse=2.)):
            terminal.select(self.child, val, prior, verdict, prior)
            self.assertNotIn("terminal", self.h)
        with patch.object(drift, "corrected", return_value=self.y+2.), \
             patch.object(drift, "score_projection", return_value=prior):
            terminal.select(self.child, val, prior, verdict, prior)
            self.assertEqual(self.h["terminal"], self.info)


if __name__ == "__main__":
    main()
