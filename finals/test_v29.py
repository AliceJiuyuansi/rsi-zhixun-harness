"""Contracts for v29 directional profiles and isolated temporary readouts."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

from test_v24 import Model, TrainingSplit, drift, fleet, np, selector, signals
import device_state as state
import health_v29 as health
import starter_guard


def flights():
    base, train = fleet()
    old = train["x"]
    eps = np.random.default_rng(29).normal(0., .002, (len(old), 67))
    gas = old[:, 18:85]
    train["x"] = np.column_stack((old[:, :85], gas+eps, gas-.5*eps, old[:, -1]))
    return base, train


class DynamicReadout(TestCase):
    def setUp(self):
        self.start, self.train = flights()
        self.cold = state.fit(self.start, self.train, state.INITIAL["A3"])
        self.h = self.cold.meta["signal_v5"]
        self.x = self.train["x"][2:10]
        self.p = drift.project(self.cold, self.x)
        self.batch = TrainingSplit(x=self.p.copy(), y=self.train["y"][2:10].copy(),
                                   projected=True, new=np.arange(8) >= 4, sha256="flight")

    def test_leg_order_level_fallback_and_shape(self):
        s = np.arange(9., dtype=float)[:, None]
        a = np.repeat(s, 55, axis=1)
        b = np.repeat(-s, 12, axis=1)
        level = health.observe(np.zeros_like(s), a, b)
        np.testing.assert_allclose(level, np.tile(np.r_[a.mean(0), b.mean(0)], 2))
        altitude = np.array([0., 2., 3., 4., 4., 3., 2., 1., 0.])[:, None]
        z = health.observe(altitude, a, b).reshape(2, 67)
        self.assertLess(z[0, 0], z[1, 0])
        np.testing.assert_allclose(z[::-1], health.observe(-altitude, a, b).reshape(2, 67))
        self.assertEqual(self.p.shape, (8, 14))
        self.assertTrue(np.all((self.p[:, 11] >= 0.) & (self.p[:, 11] <= 1.)))
        with self.assertRaises(ValueError):
            state.predict(self.h, self.p[:, :11])

    def test_all_actions_checkpoint_single_row_and_invalid(self):
        opts, obs = drift.menu(self.start.meta, "flight", dict(rmse=2.), [], 1, 0)
        self.assertEqual(set(opts), {*state.INITIAL, "A8"})
        names = selector.names(dict(obs, typed=True))
        self.assertEqual({names[i] for i in opts}, {"typed", "pooled", "pulse", "range", "dynamic", "lifetime", "hold"})
        for key, spec in state.INITIAL.items():
            if key in ("A6", "A1"):
                with self.assertRaises(ValueError):
                    state.fit(self.start, self.train, spec)
                continue
            child = state.fit(self.start, self.train, spec)
            with TemporaryDirectory() as folder:
                path = Path(folder)/"model.npz"
                child.save(path)
                again = Model.load(path)
            out = again.predict(self.x[::-1])
            np.testing.assert_allclose(out, child.predict(self.x)[::-1], atol=1.e-8)
            np.testing.assert_allclose(out, [again.predict(r[None])[0] for r in self.x[::-1]], atol=1.e-8)
            invalid = self.x.copy()
            invalid[:, 18:] = 0.
            np.testing.assert_allclose(again.predict(invalid), self.start.predict(invalid[:, :18]))

    def test_launch_prior_is_independent_of_long_clock(self):
        typed = state.fit(self.start, self.train, state.INITIAL["A7"])
        pooled = state.fit(self.start, self.train, state.INITIAL["A5"])
        t, u = (drift.project(m, self.x) for m in (typed, pooled))
        np.testing.assert_allclose(self.p[:, :11], t[:, :11], atol=1.e-8)
        np.testing.assert_allclose(self.p[:, 13], u[:, 10], atol=1.e-8)
        np.testing.assert_allclose(health.readout(self.h, self.p)[1],
                                   state.cold_v28.components(pooled.meta["signal_v5"], u)[0])
        changed = deepcopy(self.batch)
        changed["x"][:, 13] += 1000.
        for spec in drift.updates("C", self.h, 4).values():
            a, b = [state.fit(self.cold, tr, spec) for tr in (changed, self.batch)]
            self.assertEqual(a.meta, b.meta)

    def test_training_only_and_audit(self):
        with self.assertRaises(ValueError):
            health.fit(self.h, dict(self.train), [])
        with self.assertRaises(ValueError):
            health.audit(self.h, dict(self.batch))
        old = deepcopy(self.h)
        score = health.audit(self.h, self.batch)
        self.assertEqual((score["pair"], score["n"]), ([28, 29], 4))
        self.batch["y"][:4] += 1000.
        self.assertEqual(score, health.audit(self.h, self.batch))
        self.assertEqual(self.h, old)
        child = state.fit(self.cold, self.batch, state.UPDATE["A7"])
        h = child.meta["signal_v5"]
        self.assertIsNone(health.audit(h, self.batch))
        self.assertEqual(h["health"], old["health"])
        self.assertEqual(h["observed_range"], [18., 21.])

    def test_dynamic_columns_do_not_change_clock(self):
        old = deepcopy(self.batch)
        self.batch["x"][:, 11:] += 1000.
        for spec in drift.updates("C", self.h, 4).values():
            a, b = [state.fit(self.cold, tr, spec) for tr in (old, self.batch)]
            self.assertEqual(a.meta, b.meta)
            h = a.meta["signal_v5"]
            np.testing.assert_allclose(state.predict(h, self.p), starter_guard.predict(h, self.p))

    def test_bridge_expires_and_cannot_change_parent(self):
        h = dict(self.h, bridge=1., limit_only=True, posterior=True,
                 limit=[20., 3., 1., 1., 0., 1., 0., 1., 0.])
        p = self.p.copy()
        p[:, 1] = max(h["noise"], .001)
        p[:, 2] = p[:, 7] = 0.
        p[:, 3] = 8.
        p[:, 10] = 24.
        p[-1, 6] = 0.
        out = state.predict(h, p)
        self.assertEqual(out[-1], p[-1, 5])
        self.assertLess(out[0], starter_guard.predict(h, p)[0])
        child = state.fit(self.cold, self.batch, state.UPDATE["A7"])
        c = child.meta["signal_v5"]
        c.update(limit_only=True, limit=h["limit"], observed_range=[0., self.h["typical"]])
        verdict = dict(passed=True, validation=True, limit_only=True)
        before = drift.measure(self.cold, self.batch)
        with patch.object(state, "_clock_review", return_value=(before, verdict)):
            state.review(self.cold, child, self.batch, before, self.batch)
        self.assertNotIn("bridge", c)
        self.assertNotIn("posterior", self.h)


if __name__ == "__main__":
    main()
