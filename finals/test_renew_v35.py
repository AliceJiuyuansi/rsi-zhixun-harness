"""The first-release likelihood is a temporary, training-only upper bound."""
from copy import deepcopy
from unittest import TestCase, main
from unittest.mock import patch

import test_v33 as fixture
from test_v30 import state, np, TrainingSplit
import renew_v35 as renew


class Continuation(TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Innovation.setUpClass()
        cls.model = fixture.Innovation.model
        cls.p = fixture.Innovation.p.copy()
        cls.p[:, 1] = .001
        cls.p[:, 2] = cls.p[:, 7] = 0.
        cls.p[:, 3] = 6.
        cls.p[:, 4] = .86

    def release(self, name="first"):
        return TrainingSplit(x=self.p[:4].copy(), y=np.arange(20., 16., -1.),
                             new=np.ones(4, bool), sha256=name, projected=True)

    def test_only_first_release(self):
        old = deepcopy(self.model.meta)
        t = self.release()
        with self.assertRaises(ValueError):
            renew.prepare(self.model, self.model, dict(t), state.ADAPT["A11"])
        for action in ("A9", "A10", "A11"):
            child = state.fit(self.model, t, state.ADAPT[action])
            info = child.meta["signal_v5"]["renewal"]
            k = info["continuation"]
            self.assertLessEqual(len(k["rul"]), 32)
            self.assertLess(max(k["rul"]), min(t["y"]))
            newer = state.fit(child, self.release("second"), state.ADAPT[action])
            self.assertNotIn("continuation", newer.meta["signal_v5"]["renewal"])
        self.assertEqual(self.model.meta, old)

    def test_rowwise_predictions_and_bounds(self):
        child = state.fit(self.model, self.release(), state.ADAPT["A11"])
        h = child.meta["signal_v5"]
        p = self.p.copy()
        p[:3, 1] += 2.*h["noise"]
        p[4:, 4] = .2
        p[-1, 6] = 0.
        base = np.full(len(p), 22.)
        out = renew.predict(h, p, base)
        ref = renew.previous.predict(h, p, base)
        self.assertTrue(np.isfinite(out).all())
        self.assertTrue(np.any(out < ref))
        self.assertTrue(np.all(out <= ref))
        self.assertTrue(np.all(out >= ref-3.))
        np.testing.assert_array_equal(out[4:], ref[4:])
        scalar = np.concatenate([renew.predict(h, row[None], np.array([a])) for row, a in zip(p, base)])
        np.testing.assert_allclose(out, scalar, atol=1.e-10, rtol=0.)

    def test_bad_readout_reverts(self):
        t = self.release()
        child = state.fit(self.model, t, state.ADAPT["A11"])
        baseline = dict(rmse=1., fresh_rmse=.5, historic_rmse=1., worst_loss=1.1)
        verdict = dict(passed=True, validation=True, temporary=True)
        with patch.object(renew.previous, "review", return_value=(baseline, verdict)), \
                patch("drift.measure", return_value=dict(baseline, worst_loss=2.)):
            after, check = renew.review(self.model, child, t, baseline, {}, None)
        self.assertEqual(after, baseline)
        self.assertFalse(check["continuation"])
        self.assertNotIn("continuation", child.meta["signal_v5"]["renewal"])


if __name__ == "__main__":
    main()
