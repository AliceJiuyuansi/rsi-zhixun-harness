"""Contracts for conditional lifetime, same-flight prediction and readout isolation."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

from test_v29 import flights, TrainingSplit, np, state, selector, drift, Model
import lifetime_v32 as life


class Lifetime(TestCase):
    def setUp(self):
        self.start, self.train = flights()
        x = self.train["x"]
        d = np.random.default_rng(32).normal(size=(len(x), 36))
        x = self.train["x"] = np.column_stack((x[:, :-1], d, x[:, -1]))
        self.parent = state.fit(self.start, self.train, state.INITIAL["A1"])
        self.head = self.parent.meta["signal_v5"]
        self.p = state.project(self.parent, x[:12])
        self.batch = TrainingSplit(x=self.p, y=self.train["y"][:12], new=np.arange(12) >= 8,
                                   sha256="new", projected=True)

    def test_evidence_and_actions(self):
        self.assertEqual(len(state.evidence(self.parent, self.batch)), 16)
        self.assertEqual(state.evidence(self.parent, self.batch)[-1], 1)
        self.assertEqual(life.audit(self.head, self.batch)["pair"], [31, 32])
        with self.assertRaises(ValueError):
            life.audit(self.head, dict(self.batch))
        with self.assertRaises(ValueError):
            life.fit(self.head, self.batch, [np.arange(12)])
        for signal, expected in [("init", "lifetime"), ("update", "carry")]:
            self.assertEqual(selector.names(dict(task="C", typed=True, signal=signal))["A1"], expected)
        self.assertIn("A1", drift.updates("C", self.head, 4))
        old = state.fit(self.start, self.train, state.INITIAL["A3"])
        self.assertNotIn("A1", drift.updates("C", old.meta["signal_v5"], 4))
        with self.assertRaises(ValueError):
            state.fit(old, self.batch, state.UPDATE["A1"])

    def test_identical_durable_clock_and_unused_labels(self):
        head = deepcopy(self.head)
        other = deepcopy(self.batch)
        other["y"][:8] += 1234.
        updates = [state.fit(self.parent, b, state.UPDATE[k]).meta["signal_v5"]
                   for b, k in [(self.batch, "A1"), (other, "A1"), (self.batch, "A7")]]
        self.assertEqual(head, self.head)
        self.assertEqual(updates[0], updates[1])
        self.assertIn("carry", updates[0])
        updates[0].pop("carry")
        self.assertEqual(updates[0], updates[2])

    def test_batch_invariance_and_restart(self):
        model = state.fit(self.parent, self.batch, state.UPDATE["A1"])
        p = self.p.copy()
        p[:, 4] = np.linspace(.01, .99, len(p))
        p[1, 6] = 0.
        with TemporaryDirectory() as d:
            file = Path(d)/"test.npz"
            model.save(file)
            restored = Model.load(file)
            for m in (self.parent, model, restored):
                h = m.meta["signal_v5"]
                y = state.predict(h, p)
                self.assertTrue(np.all((y >= 0.) & (y <= h["max_rul"])))
                self.assertEqual(y[1], p[1, 5])
                np.testing.assert_allclose(y, [state.predict(h, r[None])[0] for r in p], atol=1.e-9)
            self.assertEqual(model.meta, restored.meta)

    def test_readout_veto_keeps_durable_candidate(self):
        model = state.fit(self.parent, self.batch, state.UPDATE["A1"])
        h = model.meta["signal_v5"]
        before = deepcopy(self.head)
        base = dict(rmse=1., worst_loss=1., fresh_rmse=1., historic_rmse=1.)
        verdict = dict(passed=True, validation=True)
        with patch.object(state, "_durable", return_value=(base, verdict)), \
             patch.object(drift, "measure", return_value=dict(base, fresh_rmse=4.)):
            score, review = state.review(self.parent, model, self.batch, base, {})
        self.assertEqual(score, base)
        self.assertTrue(review["passed"])
        self.assertFalse(review["carry"])
        self.assertNotIn("carry", h)
        self.assertEqual(self.head, before)

    def test_soft_bound_support_and_label_isolation(self):
        batch = deepcopy(self.batch)
        batch["x"][:, 4] = .9
        batch["x"][:, 6] = 1.
        batch["y"][-4:] = [70., 68., 66., 64.]
        cap = life.frontier(self.head, batch)
        self.assertEqual(cap["bottom"], 64.)
        batch["y"][:-4] = 0.
        self.assertEqual(cap, life.frontier(self.head, batch))
        with self.assertRaises(ValueError):
            life.frontier(self.head, dict(batch))
        p = batch["x"][:4].copy()
        p[:, 1], p[:, 7], p[:, 3] = cap["wear"], cap["heat"], 5.
        p[1, 4], p[2, 6] = .1, 0.
        p[3, 7] += 20.*cap["heat_sd"]
        base = np.full(len(p), 70.)
        output = life.constrain(cap, p, base)
        self.assertLess(output[0], 70.)
        self.assertGreaterEqual(output[0], 70.-1.5*cap["width"])
        np.testing.assert_array_equal(output[1:], base[1:])
        np.testing.assert_array_equal(output[::-1], life.constrain(cap, p[::-1], base))
        self.assertIsNone(life.frontier(dict(self.head, regional=True), batch))
        batch["x"][:, 4] = .1
        self.assertIsNone(life.frontier(self.head, batch))

    def test_frontier_cannot_override_a_rejected_update(self):
        parent = deepcopy(self.parent)
        model = state.fit(parent, self.batch, state.UPDATE["A1"])
        base = dict(rmse=1., worst_loss=1., fresh_rmse=1., historic_rmse=1.)
        with patch.object(state, "_durable", return_value=(base, dict(passed=False, validation=False))), \
             patch.object(life, "frontier", side_effect=AssertionError("permanent veto")):
            _, review = state.review(parent, model, self.batch, base, {})
        self.assertFalse(review["passed"])
        self.assertNotIn("frontier", model.meta["signal_v5"])
        self.assertEqual(self.head, parent.meta["signal_v5"])

    def test_isolated_rate_and_terminal_readout(self):
        model = state.fit(self.parent, self.batch, state.UPDATE["A1"])
        h = model.meta["signal_v5"]
        old = deepcopy(h)
        p = self.p.copy()
        p[:, 6] = 1.
        p[:, 1] = 50.*max(h["noise"], .001)
        p[:, 4] = .1
        h["carry"].update(snr=40., bottom=h["typical"]*.4)
        test = life.read(h, p, np.zeros(len(p)))
        self.assertTrue(np.isfinite(test).all())
        self.assertEqual(h["posterior"], old["posterior"])
        self.assertEqual(h["moments"], old["moments"])


if __name__ == "__main__":
    main()
