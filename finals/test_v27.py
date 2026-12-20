"""Cold uncertainty, training-only diagnostics and clean transition to a clock."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

from test_v24 import fleet, drift, np, Model, TrainingSplit
import cold_v27
import device_state as state
import starter_guard as guard


class ColdReadout(TestCase):
    def setUp(self):
        # Exercise the archived readout in the historical integration checks.
        pinned = patch.object(state, "cold_v28", cold_v27)
        pinned.start()
        self.addCleanup(pinned.stop)
        self.parent, self.train = fleet()
        self.first = state.fit(self.parent, self.train, state.INITIAL["A5"])
        self.h = self.first.meta["signal_v5"]
        self.band = dict(self.h, scatter=8., noise=.01, cold_band=dict(window=10., offset=16.),
                         max_rul=110.)
        self.p = np.tile([60., .01, 0., 2., 1., 44., 1., 0., 1., 0., 60.], (8, 1))

    def test_equal_device_medians_and_physical_window(self):
        start = self.parent.predict(self.train["x"][:, :18])
        y = self.train["y"]
        groups = state.sections(y)
        residuals, windows = [], []
        for g, (_, amp, rate, sigma, life) in zip(groups, self.h["profiles"], strict=True):
            healthy = g[y[g] >= .75*max(y[g])]
            residuals.append(np.quantile(y[healthy]-start[healthy], .75))
            threshold = amp*np.exp(-rate*life)+2.*sigma
            windows.append(min(life, life+np.log(threshold/amp)/rate))
        cap = 2.*max(self.h["scatter"], 1.)
        self.assertAlmostEqual(self.h["cold_band"]["offset"], np.clip(np.median(residuals), -cap, cap))
        self.assertAlmostEqual(self.h["cold_band"]["window"], np.median(windows))
        with self.assertRaises(ValueError):
            cold_v27.fit(self.h, dict(self.train), groups, start)
        with self.assertRaises(ValueError):
            cold_v27.audit(self.h, dict(self.train))

    def test_bidirectional_bound_and_censoring_without_thermal_warning(self):
        p = self.p
        p[:2, 5] += [20., -20.]
        p[1, 3] = 0.
        p[2, 1] = -.01
        p[3, 4] = .7
        p[4, 6] = 0.
        p[5:, 8] = 0.
        p[5:, 1] = -.01
        p[6, 7] = 4.
        p[7, 7] = 2.5
        out, w, _ = cold_v27.components(self.band, p)
        np.testing.assert_allclose(out, [62., 58., 57.5, 60., 44., 60., 57.5, 58.75])
        np.testing.assert_allclose(w, [1., 1., 1., 0., 0., 0., 1., .5])
        extreme = dict(self.band, cold_band=dict(window=100., offset=-16.))
        self.assertAlmostEqual(state.predict(extreme, p)[2], 52.)
        np.testing.assert_allclose(state.predict(self.band, p[::-1])[::-1], out)

    def test_only_new_valid_training_rows_in_audit(self):
        p = self.p
        p[4, 6] = 0.
        p[5, 1] = -.01
        p[6, 5] = 50.
        tr = TrainingSplit(x=p, projected=True, new=np.arange(8) >= 4, y=np.full(8, 60.))
        prior = deepcopy(self.band)
        observed = cold_v27.audit(self.band, tr)
        self.assertEqual((observed["n"], observed["lower"], observed["higher"]), (3, 1, 1))
        self.assertEqual(observed["censored"], 1)
        self.assertEqual(observed["rmse"][0], 0.)
        self.assertGreater(observed["rmse"][1], 0.)
        tr["y"][:5] = 1.e6
        self.assertEqual(observed, cold_v27.audit(self.band, tr))
        self.assertEqual(prior, self.band)
        self.assertIsNone(cold_v27.audit(self.band, self.train))

    def test_clock_and_limit_use_unmodified_projection(self):
        x = self.train["x"][3:19:2]
        p = drift.project(self.first, x)
        tr = TrainingSplit(x=p.copy(), projected=True, sha256="release", new=np.arange(8) >= 4,
                           y=self.train["y"][3:19:2])
        child = state.fit(self.first, tr, state.UPDATE["A7"])
        h = child.meta["signal_v5"]
        self.assertIn("posterior", h)
        np.testing.assert_array_equal(p, tr["x"])
        self.assertEqual(h["cold_band"], self.h["cold_band"])
        self.assertIsNone(cold_v27.audit(h, tr))
        for mode in [False, True]:
            clock = dict(h, limit_only=mode)
            expected = guard.predict(clock, p)
            clock.pop("cold_band")
            np.testing.assert_allclose(state.predict(clock, p), expected)

    def test_dispersion_requires_lower_corroboration(self):
        p = self.p
        p[:, 3] = 0.
        p[:4, 5] -= 3.
        p[1::2, 3] = 8.
        p[2:4, 1] = .1
        y = state.predict(self.band, p)
        self.assertLess(y[1], y[0])
        self.assertAlmostEqual(y[2], y[3], places=4)
        self.assertEqual(y[4], y[5])

    def test_temporary_bias_cannot_admit_a_worse_clock(self):
        x = self.train["x"][3:19:2]
        p = drift.project(self.first, x)
        tr = TrainingSplit(x=p, projected=True, sha256="release", new=np.arange(8) >= 4,
                           y=self.train["y"][3:19:2])
        tr["x"][:, 1] = 10.*self.h["noise"]
        child = state.fit(self.first, tr, state.UPDATE["A7"])
        audit = dict(tr, y=p[:, 10]+1.)
        before = dict(rmse=3., worst_loss=3.)
        after = dict(rmse=2., worst_loss=2., historic_rmse=2.)
        with patch.object(state, "transfer", return_value=[2., 1.]), patch.object(
                drift, "measure", return_value=after):
            _, verdict = state._review(self.first, child, tr, before, audit)
        self.assertTrue(verdict["validation"])
        self.assertFalse(verdict["passed"])
        self.assertIs(verdict["reference_passed"], False)
        self.assertEqual(verdict["reason"], "reference")

    def test_persistence_and_single_prediction(self):
        x = self.train["x"][::4]
        for spec in state.INITIAL.values():
            if spec.get("dynamic"):
                with self.assertRaises(ValueError):
                    state.fit(self.parent, self.train, spec)
                continue
            m = state.fit(self.parent, self.train, spec)
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/"checkpoint.npz"
                m.save(path)
                saved = Model.load(path)
                y = saved.predict(x)
                np.testing.assert_allclose(y, [m.predict(row[None])[0] for row in x], atol=1.e-7)
                np.testing.assert_allclose(y, saved.predict(x[::-1])[::-1], atol=1.e-7)


if __name__ == "__main__":
    main()
