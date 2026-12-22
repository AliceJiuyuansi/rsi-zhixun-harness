"""C release geometry and admission checks on synthetic observations."""
import json
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import sys
from pathlib import Path
import test_v13
sys.path.insert(0, str(Path(__file__).parent/"variants/lora_ver50/src"))
import test_interval_v47 as fixture
from test_v34 import np, state
import renew_v36 as arrival
import update_v39 as update


class LocalForecast(TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.IntervalClock.setUpClass()
        cls.case = fixture.IntervalClock()

    def setUp(self):
        self.p, self.h, self.x, self.y = self.case.prepare()
        self.r = self.h["renewal"]

    def test_training_only(self):
        local = self.r["local50"]
        self.assertAlmostEqual(np.exp(local["log_mass"]).sum(), 1.)
        self.assertEqual(len(local["profile"]), int(self.y.min()))
        _, other, _, _ = self.case.prepare([3, 1, 0, 2])
        np.testing.assert_allclose(local["profile"], other["renewal"]["local50"]["profile"])
        self.assertNotIn("gain", local)
        self.assertEqual(update.compare_readout(self.h, self.p, self.y[:3])["component"], "interval47")

    def test_serving_and_ablation(self):
        prior = state.predict(self.h, self.p)
        self.r["local50"]["gain"] = .75
        saved = json.loads(json.dumps(self.h, allow_nan=False))
        out = state.predict(self.h, self.p)
        for i in range(3):
            np.testing.assert_allclose(out[i:i+1], state.predict(saved, self.p[i:i+1]))
        np.testing.assert_allclose(out[::-1], state.predict(self.h, self.p[::-1]))
        self.assertEqual(saved, self.h)
        audit = update.compare_readout(self.h, self.p, self.y[:3])
        self.assertEqual(audit["component"], "local50")
        self.assertGreater(audit["changed"], 0)
        self.assertAlmostEqual(audit["previous"], np.mean((prior-self.y[:3])**2)**.5)
        self.assertAlmostEqual(audit["current"], np.mean((out-self.y[:3])**2)**.5)

    def test_outside_support(self):
        self.p[0, 6] = 0.
        self.p[1:, 1] = 100.*self.r["local50"]["noise"]
        old = state.predict(self.h, self.p)
        self.r["local50"]["gain"] = 1.
        np.testing.assert_array_equal(old, state.predict(self.h, self.p))

    def review(self, scores):
        child = SimpleNamespace(meta={"signal_v5": self.h})
        val = dict(x=self.p, new=np.array([False, False, True]), y=self.y[:3])
        def approve(*args):
            return self.ok, dict(passed=True, validation=True)
        with patch("drift.corrected", return_value=np.full(len(self.p), 68.)), patch(
                "drift.score_projection", side_effect=scores) as check:
            result, verdict = arrival.review(None, child, {}, self.ok, val, approve)
        self.assertTrue(verdict["temporary"])
        return check.call_args.args[2]

    ok = dict(rmse=1., worst_loss=1., historic_rmse=1., fresh_rmse=1.)
    bad = dict(ok, historic_rmse=5.)

    def test_same_limits_and_partial_approval(self):
        scored = self.review([self.ok, self.bad, self.ok])
        self.assertEqual(self.r["local50"]["gain"], .75)
        np.testing.assert_allclose(scored, arrival.predict(self.h, self.p, np.full(3, 68.)))

    def test_rejection_restores_t01(self):
        self.review([self.ok]+[self.bad]*4)
        self.assertNotIn("local50", self.r)
        self.assertEqual(self.r["gain"], 1.)
        self.assertIn("interval47", self.r)


if __name__ == "__main__":
    main()
