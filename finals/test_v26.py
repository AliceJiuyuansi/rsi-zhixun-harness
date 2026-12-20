"""C starter independence, conditional calibration and regional deployment."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

from test_v24 import fleet, drift, np, Model, TrainingSplit
import device_state as state
import starter_guard as guard
import thermal


class StarterExpert(TestCase):
    def setUp(self):
        self.base, self.tr = fleet()
        self.model = state.fit(self.base, self.tr, state.INITIAL["A5"])
        self.h = self.model.meta["signal_v5"]
        self.raw = self.tr["x"][3:19:2].copy()
        self.p = drift.project(self.model, self.raw)
        self.train = TrainingSplit(x=self.p, y=self.tr["y"][3:19:2], projected=True,
                                   sha256="new", new=np.arange(8) >= 4)

    def test_official_point_predictions_and_equal_device_weight(self):
        self.assertEqual(self.p.shape, (8, 11))
        np.testing.assert_allclose(self.p[:, 5], self.base.predict(self.raw[:, :18]))
        start = self.base.predict(self.tr["x"][:, :18])
        y = self.tr["y"]
        expected = np.mean([np.mean(start[g[y[g] >= .75*max(y[g])]]) for g in state.sections(y)])
        self.assertAlmostEqual(self.h["healthy_mlp"], expected)
        for action in state.INITIAL.values():
            if action.get("dynamic"):
                with self.assertRaises(ValueError):
                    state.fit(self.base, self.tr, action)
                continue
            m = state.fit(self.base, self.tr, action)
            batch = m.predict(self.raw)
            single = [m.predict(row[None])[0] for row in self.raw]
            np.testing.assert_allclose(single, batch, atol=1.e-7)
            np.testing.assert_allclose(batch, state.project(m, self.raw)[:, 10])
        bad = self.p.copy()
        bad[:, 6] = 0.
        np.testing.assert_allclose(state.predict(self.h, bad), bad[:, 5])

    def test_prior_selection_is_bounded_and_conditional(self):
        h = dict(self.h, scatter=10., healthy_mlp=40., max_rul=110.)
        p = self.p.copy()
        p[:, 0], p[:, 1], p[:, 4], p[:, 5] = 75., 0., 1., 40.
        p[1, 1] = 10.*h["noise"]
        p[2, 5] = 90.
        p[3, 5] = 74.
        nov = np.ones(8)
        nov[-2:] = 0.
        p[-2:, 5] = [45., 35.]
        heat = np.full(8, 7.)
        heat[4] = 0.
        cold = guard.cold(h, p, nov, np.zeros(8), heat, p[:, 0].copy())
        self.assertAlmostEqual(cold[0], 65.)
        np.testing.assert_allclose(cold[1:5], 75.)
        np.testing.assert_allclose(cold[-2:], [76.75, 73.25])

    def test_independent_frozen_columns_and_persistence(self):
        with self.assertRaises(ValueError):
            state.fit(self.model, dict(self.train), state.UPDATE["A7"])
        original = deepcopy(self.model.meta)
        child = state.fit(self.model, self.train, state.UPDATE["A7"])
        np.testing.assert_allclose(state.project(child, self.raw), self.p)
        self.assertEqual(self.model.meta, original)
        changed = deepcopy(self.train)
        changed["y"][:4] += 1.e4
        same = state.fit(self.model, changed, state.UPDATE["A7"])
        self.assertEqual(same.meta, child.meta)
        with self.assertRaises(ValueError):
            state.fit(child, self.train, state.UPDATE["A0"])
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"model.npz"
            child.save(path)
            saved = Model.load(path)
            np.testing.assert_allclose(saved.predict(self.raw[::-1]), child.predict(self.raw)[::-1])

    def test_weak_limit_leaves_resolved_or_mixed_observations_alone(self):
        x = self.p.copy()
        x[:, 1] = 0.
        x[:, 2], x[:, 7], x[:, 10] = 0., 0., 30.
        limit = guard.fit_limit(self.h, x, np.arange(20., 28.))
        self.assertIsNotNone(limit)
        self.assertIsNone(guard.fit_limit(self.h, x[:2], np.array([20., 21.])))
        h = dict(self.h, limit=limit)
        baseline = np.full(8, 30.)
        x[0, 1] = 1.
        result = guard.limit(h, x, baseline)
        self.assertEqual(result[0], 30.)
        self.assertLess(result[1], 30.)
        np.testing.assert_array_equal(guard.limit(dict(h, types={"active": True}), x, baseline), baseline)

    def test_regional_solution_fixes_the_low_wear_readout(self):
        child = state.fit(self.model, self.train, state.UPDATE["A7"])
        c = child.meta["signal_v5"]
        p = self.p.copy()
        p[:, 1] = np.linspace(0., .8, len(p))
        regional = guard.localize(self.h, c, p[2:6])
        self.assertIsNotNone(regional)
        self.assertIsNone(guard.localize(regional, c, p[2:6]))
        self.assertIsNone(guard.localize(self.h, c, p[:2]))
        y = state.predict(regional, p)
        np.testing.assert_allclose(y[:2], state.predict(self.h, p[:2]))
        np.testing.assert_allclose(y[-2:], thermal.predict(c, p[-2:]))

    def test_rejection_does_not_leak_into_either_model(self):
        original_parent = deepcopy(self.model.meta)
        child = state.fit(self.model, self.train, state.UPDATE["A7"])
        original = deepcopy(child.meta)
        blocked = (dict(rmse=1.e6), dict(passed=False, validation=False))
        with patch.object(state, "_review", return_value=blocked):
            _, result = state.review(self.model, child, self.train, dict(rmse=1.), dict(self.train))
        self.assertFalse(result["passed"])
        self.assertEqual(self.model.meta, original_parent)
        self.assertEqual(child.meta, original)

    def test_audit_can_select_only_fixed_readouts(self):
        original = deepcopy(self.model.meta)
        for change in (0., 100.):
            child = state.fit(self.model, self.train, state.UPDATE["A7"])
            fitted = deepcopy(child.meta["signal_v5"])
            val = dict(self.train, y=self.train["y"]+change)
            after, report = state.review(self.model, child, self.train, drift.measure(self.model, val), val)
            self.assertEqual(self.model.meta, original)
            self.assertEqual(drift.measure(child, val), after)
            selected = child.meta["signal_v5"]
            for key in ("posterior", "moments", "clock", "healthy_mlp", "consumed", "anchor"):
                self.assertEqual(fitted[key], selected[key])
            if not report["passed"]:
                self.assertEqual(fitted, selected)


if __name__ == "__main__":
    main()
