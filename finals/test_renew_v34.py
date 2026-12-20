"""Offline controls for C release isolation, deployed-parent checks and readout expiry."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

from test_v29 import flights, TrainingSplit, np, state, drift, Model
import renew_v34 as renew


class Renewal(TestCase):
    def setUp(self):
        self.start, train = flights()
        x = train["x"]
        u = np.random.default_rng(34).normal(size=(len(x), 36))
        train["x"] = np.column_stack((x[:, :-1], u, x[:, -1]))
        self.parent = state.fit(self.start, train, state.INITIAL["A1"])
        self.head = self.parent.meta["signal_v5"]
        p = state.project(self.parent, train["x"][:12])
        p[:, 6] = 1.
        p[:, 4] = .85
        p[:, 7] = 1.
        p[:, 1] = max(.001, self.head["noise"])*np.linspace(.8, 3., len(p))
        self.batch = TrainingSplit(x=p, y=np.arange(52., 28., -2.),
                                   new=np.arange(len(p)) >= 8, projected=True, sha256="renew")
        self.ref = dict(rmse=4., worst_loss=6., historic_rmse=4., fresh_rmse=2.)

    def test_train_only(self):
        old = deepcopy(self.head)
        other = deepcopy(self.batch)
        other["y"][:8] += 1000.
        for spec in renew.SPECS.values():
            child = state.fit(self.parent, self.batch, spec)
            self.assertEqual(child.meta, state.fit(self.parent, other, spec).meta)
            with self.assertRaises(ValueError):
                renew.prepare(self.parent, child, dict(self.batch), spec)
            with self.assertRaises(ValueError):
                renew.prepare(self.parent, self.parent, self.batch, spec)
        self.assertEqual(old, self.head)

    def test_local_control_and_expiry(self):
        p = self.batch["x"]
        predictions = []
        for spec in renew.SPECS.values():
            child = state.fit(self.parent, self.batch, spec)
            h = child.meta["signal_v5"]
            self.assertEqual(h["renewal"]["kind"], spec["renew"])
            base = np.full(len(p), 30.)
            pred = renew.predict(h, p, base)
            predictions.append(pred[0])
            np.testing.assert_allclose(pred, [renew.predict(h, row[None], base[:1])[0] for row in p])
            far = p.copy()
            far[:, 7] += 1000.
            np.testing.assert_allclose(renew.predict(h, far, base), base)
            changed = TrainingSplit(self.batch, sha256="next")
            reset = state.fit(child, changed, state.UPDATE["A7"])
            for key in ("renew_method", "renewal"):
                self.assertNotIn(key, reset.meta["signal_v5"])
        self.assertEqual(len(set(predictions)), 3)

    def test_restart_and_invalid_flight(self):
        model = state.fit(self.parent, self.batch, renew.SPECS["A11"])
        p = self.batch["x"].copy()
        p[1, 6] = 0.
        p[:, 1] = np.geomspace(.001, .8, len(p))
        p[:, 4] = np.linspace(.95, .1, len(p))
        with TemporaryDirectory() as folder:
            path = Path(folder)/"checkpoint.npz"
            model.save(path)
            read = Model.load(path)
        pred = state.predict(read.meta["signal_v5"], p)
        self.assertEqual(pred[1], p[1, 5])
        np.testing.assert_allclose(pred, [state.predict(model.meta["signal_v5"], x[None])[0] for x in p])

    def test_temp_rejection_isolated(self):
        old = deepcopy(self.head)
        child = state.fit(self.parent, self.batch, renew.SPECS["A9"])
        clock = child.meta["signal_v5"]["posterior"]
        passed = dict(passed=True, validation=True)
        with patch.object(state, "_legacy_review", return_value=(self.ref, passed)), \
             patch.object(drift, "measure", return_value=dict(self.ref, worst_loss=12.)):
            score, check = state.review(self.parent, child, self.batch, self.ref, {})
        self.assertTrue(check["passed"])
        self.assertFalse(check["temporary"])
        self.assertEqual(score, self.ref)
        self.assertNotIn("renewal", child.meta["signal_v5"])
        self.assertEqual(clock, child.meta["signal_v5"]["posterior"])
        self.assertEqual(old, self.head)

    def test_recovery_requires_real_gain_and_forward_safety(self):
        previous = deepcopy(self.head)
        for expected, global_loss, forward in ((True, 3., 1.), (False, 4.1, 1.), (False, 3., 5.)):
            child = state.fit(self.parent, self.batch, renew.SPECS["A10"])
            h = child.meta["signal_v5"]
            self.assertTrue(h.get("limit"))
            block = dict(passed=False, validation=False, reason="validation",
                         cycle_noise=1., forward_rmse=[2., forward])
            score = dict(self.ref, rmse=global_loss, historic_rmse=3.)
            with patch.object(state, "_legacy_review", return_value=(score, block)), \
                 patch.object(drift, "measure", return_value=score):
                _, check = state.review(self.parent, child, self.batch, self.ref, {})
            self.assertEqual(check["recovered"], expected)
            self.assertEqual(check["passed"], expected)
            self.assertEqual(self.head, previous)


if __name__ == "__main__":
    main()
