"""C cold-start readout, data separation and first promotion checks."""
from copy import deepcopy
from unittest import TestCase, main
from unittest.mock import patch

from test_v24 import fleet, drift, np, TrainingSplit
import cold_v27
import cold_v28
import device_state as state
import starter_guard


class ColdRisk(TestCase):
    def setUp(self):
        self.h = dict(scatter=8., typical=78., noise=.01, max_rul=110.,
                      cold_band=dict(window=10., offset=16.))
        self.p = np.tile([60., 0., 0., 12., 1., 48., 1., 0., 1., 0., 60.], (8, 1))

    def test_negative_wear_and_starter_vote(self):
        p = self.p
        p[:, 1] = [-.005, -.01, -.015, -.02, -.05, -.005, -.005, -.02]
        p[5:7, 5] = [44., 42.]
        p[7, 3] = 2.
        ref = cold_v27.components(self.h, p)[0]
        y = state.predict(self.h, p)
        np.testing.assert_allclose((ref-y)[[0, 1, 2, 3, 4, 5, 7]], [0., 0., 2.5, 5., 5., 1.25, 1.])
        self.assertGreater(ref[6]-y[6], ref[5]-y[5])
        self.assertTrue(np.all((ref >= y) & (y >= 0.) & (ref-y <= 5.)))

    def test_overlapping_warnings_invalid_gas_and_permutation(self):
        p = self.p
        p[0, 7] = 8.
        p[1, [5, 10]] += 25.
        p[2:, 1] = -.03
        p[2, 7] = 10.
        p[3, 6] = 0.
        p[4, 4] = .7
        p[5, 8] = 0.
        p[6, 3] = 0.
        p[7, 1], p[7, 7] = .2, 9.
        before = p.copy()
        y, ref, _ = cold_v28.components(self.h, p)
        np.testing.assert_allclose(ref-y, [5., 5., 5., 0., 0., 0., 0., 0.], atol=1.e-8)
        self.assertEqual(y[3], p[3, 5])
        np.testing.assert_allclose(y, state.predict(self.h, p[::-1])[::-1])
        np.testing.assert_allclose(y, [state.predict(self.h, row[None])[0] for row in p])
        np.testing.assert_array_equal(p, before)

    def test_clear_wear_rules_out_heat_only_adjustment(self):
        self.p[:, 7] = 8.
        self.p[:, 1] = .03
        ref = cold_v27.components(self.h, self.p)[0]
        np.testing.assert_array_equal(state.predict(self.h, self.p), ref)

    def test_no_change_outside_exposure_or_above_reference(self):
        rng = np.random.default_rng(28)
        p = np.repeat(self.p, 100, axis=0)
        p[:, 1] = rng.normal(0., .02, len(p))
        p[:, 4] = rng.uniform(.5, 1., len(p))
        p[:, 5] = rng.uniform(30., 60., len(p))
        p[:, 7] = rng.uniform(-1., 10., len(p))
        p[:, 8] = rng.uniform(0., 1., len(p))
        p[:, 10] = rng.uniform(0., 100., len(p))
        ref, weight, _ = cold_v27.components(self.h, p)
        pred = state.predict(self.h, p)
        np.testing.assert_array_equal(pred[weight == 0.], ref[weight == 0.])
        self.assertTrue(np.all((pred <= ref) & (pred >= 0.) & (ref-pred <= 5.+1.e-8)))
        self.assertTrue((pred < ref).any())

    def test_diagnostic_uses_only_unconsumed_training_labels(self):
        p = self.p
        p[:, 1], p[7, 6] = -.02, 0.
        tr = TrainingSplit(x=p, y=np.full(len(p), 50.), new=np.arange(8) >= 4, projected=True)
        check = cold_v28.audit(self.h, tr)
        self.assertEqual((check["pair"], check["n"], check["lower"]), ([27, 28], 3, 3))
        self.assertEqual(check["signals"]["wear"], 3)
        self.assertEqual(check["mean_change"], -5.)
        self.assertAlmostEqual(check["bias"][0]-check["bias"][1], 5.)
        tr["y"][[0, 1, 7]] = 1.e8
        self.assertEqual(check, cold_v28.audit(self.h, tr))
        with self.assertRaises(ValueError):
            cold_v28.audit(self.h, dict(tr))
        self.assertIsNone(cold_v28.audit(dict(self.h, posterior=True), tr))


class Promotion(TestCase):
    def setUp(self):
        base, train = fleet()
        self.parent = state.fit(base, train, state.INITIAL["A5"])
        self.h = self.parent.meta["signal_v5"]
        self.p = drift.project(self.parent, train["x"][3:19:2])
        self.tr = TrainingSplit(x=self.p, y=train["y"][3:19:2], new=np.arange(8) >= 4,
                                projected=True, sha256="released")
        self.child = state.fit(self.parent, self.tr, state.UPDATE["A7"])

    def test_no_transient_inputs_to_clock_or_region(self):
        h = self.child.meta["signal_v5"]
        self.assertEqual(h["transfer"], 28)
        for limited in (False, True):
            mature = dict(h, limit_only=limited)
            with patch.object(cold_v28, "components", side_effect=AssertionError):
                np.testing.assert_array_equal(state.predict(mature, self.p),
                                              starter_guard.predict(mature, self.p))

    def test_extra_margin_is_bounded_by_reference_and_excludes_fresh_data(self):
        tr = self.tr
        before = dict(rmse=3., worst_loss=4., fresh_rmse=2.)
        fixed = dict(rmse=4., worst_loss=4.1, fresh_rmse=8.)
        chosen = (dict(rmse=3.6, worst_loss=4.5, fresh_rmse=4.),
                  dict(passed=True, validation=True, limit_only=True))
        with patch.object(state, "_select", return_value=chosen), patch.object(
                drift, "score_projection", return_value=fixed), patch.object(
                    state, "_limit_safe", wraps=state._limit_safe) as check:
            _, verdict = state.review(self.parent, self.child, tr, before, dict(tr))
        self.assertTrue(verdict["passed"])
        self.assertEqual(check.call_args.args[0], dict(rmse=3.5, worst_loss=4.1, fresh_rmse=2.))
        self.assertEqual(before["rmse"], 3.)

    def test_fixed_comparator_and_deployed_veto(self):
        tr = self.tr
        val = dict(tr)
        original = deepcopy(self.child.meta)
        expected = drift.score_projection(self.h, val, cold_v27.components(self.h, self.p)[0])
        def select(parent, child, train, before, audit):
            self.assertEqual(before, expected)
            child.meta["signal_v5"] = dict(child.meta["signal_v5"], limit_only=True)
            return dict(rmse=2., worst_loss=2.), dict(passed=True, validation=True, limit_only=True)
        with patch.object(state, "_select", side_effect=select):
            _, check = state.review(self.parent, self.child, tr, dict(rmse=1., worst_loss=1.), val)
        self.assertFalse(check["deployed_safe"])
        self.assertFalse(check["passed"])
        self.assertEqual(self.child.meta, original)


if __name__ == "__main__":
    main()
