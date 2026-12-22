"""C release-window uncertainty and the relative veto on identical fits."""
import json
from unittest import TestCase, main
from unittest.mock import patch

import sys
from pathlib import Path
import test_v13
sys.path.insert(0, str(Path(__file__).parent/"variants/lora_ver51/src"))
import test_interval_v47 as fixture
from test_v34 import np, state
import renew_v36 as arrival
import update_v39 as update


class Window(TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.IntervalClock.setUpClass()
        cls.case = fixture.IntervalClock()

    def setUp(self):
        self.p, self.h, self.x, self.y = self.case.prepare()
        self.info = self.h["renewal"]
        self.window = self.info["window51"]

    def test_training_prefix(self):
        _, other, _, _ = self.case.prepare([3, 0, 1, 2])
        for key in ("profile", "log_mass", "earlier", "earlier_log"):
            np.testing.assert_allclose(self.window[key], other["renewal"]["window51"][key])
        self.assertAlmostEqual(np.exp(self.window["log_mass"]).sum(), 1.)
        self.assertAlmostEqual(np.exp(self.window["earlier_log"]).sum(), .2)
        self.assertEqual(len(self.window["earlier"]), int(np.ptp(self.y))+1)
        self.assertNotIn("gain", self.window)

    def test_serve_and_ablate(self):
        # Exercise both active branches on a shorter-than-pooled fixture.
        self.info["interval47"]["span"] = self.info["lifetime"]+self.info["period"]
        old = state.predict(self.h, self.p)
        for mode in ("forward", "overlap"):
            self.window.update(mode=mode, gain=.75)
            saved = json.loads(json.dumps(self.h, allow_nan=False))
            now = state.predict(self.h, self.p)
            for i in range(len(now)):
                np.testing.assert_allclose(now[i:i+1], state.predict(saved, self.p[i:i+1]))
            np.testing.assert_allclose(now[::-1], state.predict(self.h, self.p[::-1]))
            self.assertEqual(saved, self.h)
            audit = update.compare_readout(self.h, self.p, self.y[:3])
            self.assertEqual(audit["component"], "window51")
            self.assertGreater(audit["changed"], 0)
            self.assertAlmostEqual(audit["previous"], np.mean((old-self.y[:3])**2)**.5)
            self.assertAlmostEqual(audit["current"], np.mean((now-self.y[:3])**2)**.5)

    def test_early_credit_is_local(self):
        self.p[:, 1] = self.window["wear"]*self.window["noise"]
        self.p[:, 20:32] = self.info["origin42"]
        self.info["interval47"]["span"] = self.info["lifetime"]+self.info["period"]
        guess = np.full(len(self.p), 60.)
        steps = arrival.proposals(self.p, self.info, guess, guess)
        self.assertTrue((steps["overlap"] > 0.).all())
        self.assertTrue((steps["overlap"] <= .5*self.info["period"]+1.e-9).all())

    def test_long_life_no_extra_credit(self):
        self.info["interval47"]["span"] = self.info["lifetime"]
        guess = np.zeros(len(self.p))
        steps = arrival.proposals(self.p, self.info, guess, guess)
        self.assertTrue((steps["overlap"] <= 0.).all())

    def test_invalid_or_late(self):
        self.p[0, 6] = 0.
        self.p[1:, 1] = 100.*self.window["noise"]
        old = state.predict(self.h, self.p)
        for mode in ("forward", "overlap"):
            self.window.update(mode=mode, gain=1.)
            np.testing.assert_array_equal(old, state.predict(self.h, self.p))

    def admit(self, scores):
        self.audit = {}
        steps = dict(forward=np.ones(3), overlap=-np.ones(3))
        with patch("drift.score_projection", side_effect=scores):
            return arrival.admit(self.info, self.h, {}, np.zeros(3), self.ok,
                                 {k: 2. for k in self.ok}, steps, self.audit)

    ok = dict(rmse=1., worst_loss=1., historic_rmse=1., fresh_rmse=1.)
    worse = {k: 1.1 for k in ok}
    better = dict(ok, fresh_rmse=.9)
    unsafe = dict(better, historic_rmse=3.)

    def test_dominated_under_absolute_caps(self):
        self.assertEqual(self.admit([self.worse, self.ok]), self.ok)
        self.assertNotIn("window51", self.info)
        self.assertIn("interval47", self.info)
        self.assertTrue(all(t["rejected"] == ["dominated"] for t in self.audit["window_trials"]))

    def test_alternative_and_hard_limits(self):
        self.assertEqual(self.admit([self.worse, self.unsafe, self.better]), self.better)
        self.assertEqual(self.window["mode"], "overlap")
        self.assertEqual(self.window["gain"], .75)

    def test_absolute_caps_cannot_be_overridden(self):
        self.assertEqual(self.admit([self.unsafe]*8), self.ok)
        self.assertNotIn("window51", self.info)


if __name__ == "__main__":
    main()
