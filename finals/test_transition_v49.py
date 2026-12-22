"""C transition tests using synthetic releases and the real C serving path."""
from copy import deepcopy
import json
from unittest import TestCase, main
from unittest.mock import patch

# Exercise the archived v49 readouts in this historical test process.
import sys
from pathlib import Path
import test_v13  # establishes the shared source directory
sys.path.insert(0, str(Path(__file__).parent/"variants/lora_ver49/src"))
import test_interval_v47 as fixture
from test_v34 import np, TrainingSplit, state
import transition_v49 as transition
import update_v39 as update


class Transition(TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.IntervalClock.setUpClass()
        cls.case = fixture.IntervalClock()

    def setUp(self):
        self.p, self.h, x, y = self.case.prepare()
        self.train = TrainingSplit(x=x, y=y, projected=True, sha256="first",
                                   new=np.ones(4, dtype=bool))
        self.val = dict(x=self.p, y=y[:3].copy(), new=np.arange(3) == 2)
        self.metrics = dict(rmse=100., historic_rmse=100., fresh_rmse=100., worst_loss=100.)
        self.bad = dict(self.metrics, worst_loss=1000.)

    def test_path_follows_training_direction_and_ignores_order(self):
        x, y = self.train["x"].copy(), self.train["y"]
        x[:, 20:32] = (y.mean()-y)[:, None]/3.
        a = transition.fit_path(x, y, 3., .01)
        b = transition.fit_path(x[::-1], y[::-1], 3., .01)
        np.testing.assert_allclose(a["tangent"], 1.)
        for key in ("anchor", "tangent", "projection", "wear", "center"):
            np.testing.assert_allclose(a[key], b[key])
        eigenvalues = np.linalg.eigvalsh(a["projection"])
        self.assertTrue((eigenvalues > -1.e-10).all() and (eigenvalues < 1.).all())

    def test_overlap_needs_reliable_device_and_respects_observations(self):
        h = dict(typical=80., kappa=3.)
        x = np.zeros((4, 35))
        y = np.array([57., 53., 52., 51.])
        state = {}
        transition.fit_overlap(state, h, x, y, .01, 20, 1.)
        self.assertFalse(state)
        transition.fit_overlap(state, h, x, y+24., .01, 20, 0.)
        self.assertFalse(state)
        transition.fit_overlap(state, h, x, y, .01, 20, 0.)
        self.assertIn("overlap", state)
        mu = np.array(state["overlap"]["mu"])
        before = np.array([49., 49.])
        change = mu[[71, 34]]
        after = transition.overlap(state, change, before)
        self.assertGreater(after[0], 60.)
        self.assertAlmostEqual(after[1], 49.)
        np.testing.assert_allclose(transition.overlap(state, change[::-1], before)[::-1], after)
        self.assertTrue((after <= before+.35*state["overlap"]["scale"]).all())

    def test_partial_release_and_missing_validation_split_skip(self):
        saved = deepcopy(self.h)
        for val in ({"x": self.p}, dict(self.val, new=np.zeros(3, bool)),
                    dict(self.val, new=np.ones(3, bool))):
            result = transition.select(self.h, self.train, val, self.metrics, {})
            self.assertIs(result, self.metrics)
        self.train["new"][0] = False
        result = transition.select(self.h, self.train, self.val, self.metrics, {})
        self.assertIs(result, self.metrics)
        self.assertEqual(saved, self.h)

    def test_rejected_proposals_leave_accepted_head_intact(self):
        saved = deepcopy(self.h)
        audit = {}
        with patch("drift.score_projection", return_value=self.bad):
            result = transition.select(self.h, self.train, self.val, self.metrics, audit)
        self.assertIs(result, self.metrics)
        self.assertEqual(saved, self.h)
        self.assertNotIn("transition_mass", audit)

    def test_selection_and_serving_use_identical_mass(self):
        audit = {}
        with patch("drift.score_projection", side_effect=[self.bad, self.metrics]) as score:
            transition.select(self.h, self.train, self.val, self.metrics, audit)
        self.assertEqual(audit["transition_mass"], .75)
        self.assertEqual(self.h["renewal"]["transition49"]["mass"], .75)
        np.testing.assert_allclose(score.call_args.args[2], state.predict(self.h, self.p))

    def test_query_locality_and_exact_ablation(self):
        prior = state.predict(self.h, self.p)
        transition.select(self.h, self.train, self.val, self.metrics, {})
        saved = json.loads(json.dumps(self.h, allow_nan=False))
        deployed = state.predict(self.h, self.p)
        np.testing.assert_allclose(deployed, state.predict(self.h, self.p[::-1])[::-1])
        for i in range(len(self.p)):
            np.testing.assert_allclose(deployed[i:i+1], state.predict(saved, self.p[i:i+1]))
        y = self.val["y"]
        audit = update.compare_readout(self.h, self.p, y)
        durable = state.predict({k: v for k, v in self.h.items() if k != "renewal"}, self.p)
        self.assertEqual(audit["component"], "transition49")
        self.assertGreater(audit["changed"], 0)
        for key, pred in (("previous", prior), ("current", deployed), ("durable", durable)):
            self.assertAlmostEqual(audit[key], np.sqrt(np.mean((pred-y)**2)))
        self.assertEqual(saved, self.h)

    def test_short_life_uses_fleet_only_under_uncertainty(self):
        for weak, heat, expected in ((1., 0., True), (0., 0., False), (1., 3., False)):
            h = deepcopy(self.h)
            r = h["renewal"]
            h["typical"] = r["lifetime"]+2.*r["period"]
            r.update(weak44=weak, heat=heat, regularity=0.)
            transition.select(h, self.train, self.val, self.metrics, {})
            fit = r["transition49"]
            self.assertEqual("fleet" in fit, expected)
            if expected:
                self.assertGreater(fit["reliance"], 0.)
                self.assertAlmostEqual(np.exp(fit["mass_prior"]).sum(), 1.)
                p = self.p.copy()
                p[1, 6] = 0.
                current = np.full(len(p), 65.)
                out = transition.combine(p, fit, current, np.full(len(p), 60.), np.ones(len(p)))
                self.assertTrue(np.isfinite(out).all())
                self.assertEqual(out[1], current[1])
                self.assertGreater(np.max(abs(out-current)), 0.)

    def test_held_out_values_do_not_fit_the_path(self):
        heads = [deepcopy(self.h), deepcopy(self.h)]
        reference = dict(self.val, y=self.val["y"]+5.)
        for h, val in zip(heads, (self.val, reference)):
            transition.select(h, self.train, val, self.metrics, {})
        self.assertEqual(heads[0]["renewal"]["transition49"],
                         heads[1]["renewal"]["transition49"])

    def test_late_or_invalid_query_gets_no_temporary_adjustment(self):
        transition.select(self.h, self.train, self.val, self.metrics, {})
        fit = self.h["renewal"]["transition49"]
        p = self.p.copy()
        p[0, 6] = 0.
        p[1:, 1] = fit["noise"]*(fit["wear"]+fit["edge"]+10.)
        current = np.full(len(p), 65.)
        out = transition.combine(p, fit, current, np.full(len(p), 60.), np.ones(len(p)))
        np.testing.assert_array_equal(out, current)

    def test_zero_gain_forecast_keeps_parent_and_pending_training_labels(self):
        parent = self.case.case.model
        saved = deepcopy(parent.meta)
        # A matching gas signature lets the independent forecast operate
        # even if the cold parent underestimated the release lifetime.
        self.train["x"][:, 20:32] = 1.
        self.p[:, 20:32] = 1.
        child = state.fit(parent, self.train, update.SPECS["A15"])

        def veto(*args):
            child.meta["signal_v5"].pop("renewal")
            return self.bad, dict(rate={}, passed=False, validation=False, reason="transfer")

        with patch.object(update.previous, "review", side_effect=veto), patch(
                "drift.measure", side_effect=[self.bad]*4+[self.metrics]):
            _, verdict = update.review(parent, child, self.train, self.metrics, self.val, None)
        self.assertTrue(verdict["passed"] and verdict["temporary"])
        self.assertTrue(verdict["rate"]["transition_active"])
        self.assertTrue(verdict["rate"]["overlay"])
        self.assertTrue(verdict["rate"]["transition_recovery"])
        self.assertEqual(saved, parent.meta)
        h = child.meta["signal_v5"]
        self.assertEqual(h["consumed"], saved["signal_v5"]["consumed"])
        self.assertNotIn("posterior", h)
        self.assertEqual(h["renewal"]["gain"], 0.)
        audit = update.compare_readout(h, self.p, self.val["y"])
        self.assertAlmostEqual(audit["previous"], audit["durable"])
        self.assertGreater(audit["changed"], 0)
        self.assertGreater(abs(audit["current"]-audit["durable"]), 1.e-6)


if __name__ == "__main__":
    main()
