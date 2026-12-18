"""Device curves, released-window isolation, dual review and the v21 action protocol."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_v13 import TrainingSplit, adaptation, drift, head, np, rows, selector
import cold_start
import trajectory


class DeviceCurves(unittest.TestCase):
    def setUp(self):
        a, b = np.arange(20.), np.arange(24.)
        self.groups = np.split(np.arange(44), [20])
        self.train = TrainingSplit(y=np.r_[19.-a, 23.-b])
        self.z = np.column_stack((np.r_[a+1., b+3.], np.zeros(44)))

    def test_pava_merges_reversals_and_ties_by_support(self):
        y = np.arange(8., -1., -1.)
        # Initial block sizes are 3, 2, 2, 2. A weighted merge differs from
        # averaging block means. A reversal can also create a new tie.
        q = np.repeat([4., 0., 3., 6.], [3, 2, 2, 2])
        np.testing.assert_allclose(trajectory._monotone(q, y), [[2.4, 6.], [3., 2.5], [6., .5]])
        q = np.repeat([2., 4., 0., 6.], [3, 2, 2, 2])
        np.testing.assert_allclose(trajectory._monotone(q, y), [[2., 5.], [6., .5]])

    def test_fit_boundary_and_insufficient_support(self):
        fit = trajectory.fit_curves
        for invalid in (dict(self.train), TrainingSplit(self.train, projected=True)):
            self.assertRaises(ValueError, fit, invalid, self.groups, self.z)
        self.assertIsNone(fit(self.train, self.groups[:1], self.z))
        self.assertIsNone(fit(self.train, [g[:8] for g in self.groups], self.z))
        self.assertIsNone(fit(self.train, self.groups, np.zeros_like(self.z)))

    def test_per_device_inversion_and_missing_gas(self):
        spec = trajectory.fit_curves(self.train, self.groups, self.z)
        self.assertEqual(len(spec["maps"]), 2)
        self.assertAlmostEqual(spec["length"], 21.)
        for curve in spec["maps"]:
            q, y = np.asarray(curve).T
            self.assertTrue(np.all(np.diff(q) > 0.))
            self.assertTrue(np.all(np.diff(y) < 0.))
        h = dict(fleet=dict(curves=spec))
        gas = np.zeros((3, 35))
        gas[:, 0] = [8., 12., 0.]
        fallback = np.array([99., 99., 7.])
        with patch.object(cold_start, "_gas", side_effect=lambda _, x: x[:, :2]):
            out = trajectory.project_curves(h, gas, fallback)
            # Device A follows y=20-z0, device B follows y=26-z0.
            np.testing.assert_allclose(out, [[12., 18.], [8., 14.], [7., 7.]])
            singles = [trajectory.project_curves(h, x[None], v[None])[0]
                       for x, v in zip(gas, fallback)]
            np.testing.assert_allclose(singles, out)


class ReleasedCalibration(unittest.TestCase):
    def setUp(self):
        self.h = dict(head(), transfer=9, trajectories=2, fleet=dict(curves=dict(length=80.)))
        self.t = rows([64., 61., 58., 55., 5.])
        self.t["new"][-1] = False
        self.t["x"] = np.column_stack((self.t["x"], np.tile([72., 54., 63.], (5, 1))))
        self.x = self.t["x"][:2].copy()
        self.x[1, 1] = .12

    def apply(self, parent, key="A7"):
        child = deepcopy(parent)
        spec = drift.updates("C", parent, int(self.t["new"].sum()))[key]
        adaptation.calibrate("C", child, self.t, spec)
        return child

    def test_released_training_rows_only(self):
        spec = drift.updates("C", self.h, 4)["A7"]
        for invalid in (dict(self.t), TrainingSplit(self.t, projected=False),
                        TrainingSplit(self.t, new=np.zeros(5, bool))):
            self.assertRaises(ValueError, trajectory.update, self.h, invalid, spec)
        h = self.apply(self.h)
        self.t["x"][-1] = 1.e6
        self.t["y"][-1] = 1.e6
        self.assertEqual(h, self.apply(self.h))
        self.assertNotIn("bank", self.h)
        self.assertEqual(h["bank"][-1]["n"], 4)

    def test_zero_gain_and_locality_preserve_cold_output(self):
        cold = self.x[:, 3]
        np.testing.assert_array_equal(adaptation.predict("C", self.h, self.x), cold)
        h = self.apply(self.h)
        deployed = adaptation.predict("C", h, self.x)
        self.assertNotEqual(deployed[0], cold[0])
        self.assertEqual(deployed[1], cold[1])
        np.testing.assert_allclose(deployed, [trajectory.read(h, x[None])[0] for x in self.x])
        h["bank"][-1]["gain"] = 0.
        np.testing.assert_array_equal(trajectory.read(h, self.x), cold)
        self.assertRaises(ValueError, trajectory.read, h, self.x[:, :-1])

    def test_outlook_does_not_enter_history(self):
        h = self.apply(self.h)
        self.assertIn("outlook", h)
        self.assertNotIn("forecast", h["bank"][-1])
        clean = deepcopy(h)
        clean.pop("outlook")
        core = trajectory.read(h, self.x, persistent=True)
        np.testing.assert_array_equal(core, trajectory.read(clean, self.x))
        self.assertNotEqual(core[0], trajectory.read(h, self.x)[0])
        self.t["y"] -= 12.
        for key in ("A7", "A0"):
            self.assertEqual(self.apply(h, key), self.apply(clean, key))
        self.assertNotIn("outlook", self.apply(h, "A0"))

    def test_cautious_routing(self):
        self.h["fleet"].update(mode="cautious")
        self.t["x"][:4, 3] = 60.
        self.h["fleet"]["curves"]["half_iqr"] = 3.
        self.assertFalse(trajectory.choose_alignment(self.h, self.t)["aligned"])
        self.t["x"][:4, 3] += 20
        h = self.apply(self.h)
        self.assertTrue(h["alignment"]["aligned"])
        self.t["x"][:4, 3] -= 20
        self.assertEqual(h["alignment"], self.apply(h)["alignment"])
        self.assertRaises(ValueError, trajectory.choose_alignment, self.h, dict(self.t))

    def test_small_or_flat_release(self):
        for n in (1, 2, 3):
            self.t["new"] = np.arange(5) < n
            self.assertEqual(set(drift.updates("C", self.h, n)), {"A0"})
            h = self.apply(self.h, "A0")
            self.assertNotIn("outlook", h)
            self.assertTrue(np.isfinite(trajectory.read(h, self.x)).all())
        self.t["new"] = np.arange(5) < 4
        self.t["y"][:] = 0.
        self.assertNotIn("outlook", self.apply(self.h))

    def test_unsafe_core_or_deployment_veto(self):
        parent = SimpleNamespace(meta=dict(profile="C", signal_v5=self.h))
        normal = dict(rmse=2., worst_loss=3., historic_rmse=2.)
        for bad_core in (False, True):
            child = SimpleNamespace(meta=dict(profile="C", signal_v5=self.apply(self.h)))
            def measure(model, val):
                h = model.meta["signal_v5"]
                if h.get("bank") and ("outlook" not in h) == bad_core:
                    return dict(normal, worst_loss=9.)
                return normal
            with patch.object(drift, "measure", side_effect=measure):
                _, review = drift.select_update("C", parent, child, self.t, normal, {})
            self.assertFalse(review["passed"])
            self.assertFalse(review["validation"])
            self.assertIn("outlook", child.meta["signal_v5"])
            self.assertNotIn("bank", self.h)

    def test_review_reduces_gain_without_refitting(self):
        parent = SimpleNamespace(meta=dict(profile="C", signal_v5=self.h))
        h = self.apply(self.h)
        child = SimpleNamespace(meta=dict(profile="C", signal_v5=h))
        normal = dict(rmse=2., worst_loss=3., historic_rmse=2.)
        local = h["bank"][-1]
        original = deepcopy(local)
        def measure(model, val):
            candidate = model.meta["signal_v5"]
            if candidate.get("bank") and candidate["bank"][-1]["gain"] == original["gain"]:
                return dict(normal, historic_rmse=8.)
            return normal
        with patch.object(drift, "measure", side_effect=measure):
            _, review = drift.select_update("C", parent, child, self.t, normal, {})
        self.assertTrue(review["passed"])
        self.assertEqual(local, dict(original, gain=.5*original["gain"]))


class CandidateProtocol(unittest.TestCase):
    def test_invalid_output_is_distinct_from_deliberate_hold(self):
        obs = dict(task="C", signal="init", val=10., robust=True, word=True, route=True,
                   voluntary=True, choices={"A5": {}, "A7": {}, "A8": None})
        for raw, expected, invalid in [("hold", "A8", False), ('{"choice":"hold"}', "A8", False),
                                       ("cautious", "A5", False), ("fusion", "A7", False),
                                       ("fusion hold", "A7", True), ("thermal", "A7", True),
                                       ("", "A7", True)]:
            with self.subTest(raw=raw):
                calls = []
                rnd = SimpleNamespace(max_output_tokens=40, model=lambda *args, **kw:
                                      SimpleNamespace(call_id="mock", text=raw, response={}))
                key, reason = selector.choose(rnd, obs, calls)
                self.assertEqual((key, bool(reason)), (expected, invalid))
                self.assertEqual(calls[0]["fallback"], reason)
                self.assertEqual(calls[0]["choice"], expected)
                self.assertEqual(calls[0]["raw"], raw)


if __name__ == "__main__":
    unittest.main()
