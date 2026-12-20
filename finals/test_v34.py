"""Controller action, feedback and projection provenance on synthetic engines."""
import json
from types import SimpleNamespace
from unittest import TestCase, main

import test_v33 as fixture
from test_v29 import Model, TrainingSplit, np, state, drift
import control_v34 as ctrl
import selector


class Controller(TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Innovation.setUpClass()
        cls.train = fixture.Innovation.train
        paths = fixture.flatten(fixture.Innovation.inputs[0], extend=True)[0]
        cls.base = Model("regression", paths, [], cls.train["x"][:, :18], cls.train["y"])
        cls.base.meta["profile"] = "C"

    def setUp(self):
        self.metrics = dict(rmse=2., historic_rmse=1.9, fresh_rmse=2.5, worst_loss=3.)

    def test_cold(self):
        t = self.train
        opts, obs = drift.menu(self.base.meta, t["sha256"], self.metrics, [], 1, 0, control=True)
        self.assertEqual(list(opts), [*state.COLD, "A8"])
        fleet = state.evidence(self.base, t)
        c = ctrl.state(self.base, t, self.metrics, fleet)
        self.assertEqual(c["fleet"], ctrl.rounded(fleet))
        self.assertIn("gas", c)
        self.assertIsNone(ctrl.audit(self.base, t))
        with self.assertRaises(ValueError):
            ctrl.state(self.base, dict(t), self.metrics, fleet)
        obs.update(control=c, typed=True, clock=True, word=True)
        msg = json.loads(selector.transfer_messages(obs)[0]["content"])
        self.assertEqual(msg["choices"], ["lifetime", "health", "curve", "robust", "hold"])
        self.assertNotIn("round", msg)

    def test_retry_and_control(self):
        model = state.fit(self.base, self.train, state.COLD["A10"])
        p = state.project(model, self.train["x"][:8])
        t = TrainingSplit(x=p, y=self.train["y"][:8], projected=True, sha256="another", new=np.arange(8) >= 4)
        audit = ctrl.audit(model, t)
        self.assertEqual(audit["action"][-1], "curve")
        history = [dict(choice="A1", steps=1, train="another", accepted=False)]
        choices, obs = drift.menu(model.meta, "another", self.metrics, history, 4, 4, control=True)
        self.assertNotIn("A1", choices)
        obs.update(typed=True, clock=True, word=True, robust=True, voluntary=True,
                   control=ctrl.state(model, t, self.metrics, state.evidence(model, t), audit),
                   rejected_delta=drift.retry_delta(self.metrics, dict(fresh_rmse=5., historic_rmse=1.9)),
                   reject=ctrl.rejection(dict(review=dict(reason="validation", forward_rmse=[2., 3.]),
                                             gain=-.01), "drift_hold"))
        reply = SimpleNamespace(text="pace", response={}, call_id="sim")
        calls = []
        rnd = SimpleNamespace(max_output_tokens=10, model=lambda *a, **kw: reply)
        choice, why = selector.choose(rnd, obs, calls)
        self.assertFalse(why)
        self.assertEqual(choice, "A11")
        record = calls[0]["observation"]
        self.assertEqual(record["retry"], ["carry"])
        self.assertEqual(record["fresh_history_pct"], [100., 0.])
        self.assertEqual(record["reject"]["gain_pct"], -1.)
        for key in ("expert", "shift", "state", "error", "check", "cold_bias", "cold_rmse"):
            self.assertIn(key, record)
        self.assertEqual(state.fit(model, t, choices[choice]).meta["signal_v5"]["renew_method"], "pace")
        reply.text = "hold"
        self.assertEqual(selector.choose(rnd, obs, calls)[0], "A8")
        reply.text = "carry"
        self.assertTrue(selector.choose(rnd, obs, calls)[1])


if __name__ == "__main__":
    main()
