"""SDK-facing ver35 invariants independent of the remote sampler."""
import json
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import test_v34 as old
import control_v35
import selector


class Policy(TestCase):
    @classmethod
    def setUpClass(cls):
        old.Controller.setUpClass()
        cls.base, cls.train = old.Controller.base, old.Controller.train

    def test_start_and_retry(self):
        metrics = dict(rmse=3., worst_loss=4.)
        choices, obs = old.drift.menu(self.base.meta, self.train["sha256"], metrics, [], 1, 0, control=35)
        self.assertEqual(list(choices), ["A1", "A12", "A8"])
        fleet, control, audit = control_v35.observe(self.base, self.train, metrics)
        self.assertIsNone(audit)
        obs.update(lean=True, typed=True, clock=True, word=True, fleet=fleet, control=control)
        body = json.loads(selector.transfer_messages(obs)[0]["content"])
        self.assertEqual(body["choices"], ["lifetime", "scale", "hold"])
        self.assertNotIn("round", body)
        model = old.state.fit(self.base, self.train, choices["A12"])
        h = model.meta["signal_v5"]
        p = old.state.project(model, self.train["x"][:8])
        self.assertEqual(p.shape, (8, 19))
        t = old.TrainingSplit(x=p, y=self.train["y"][:8], projected=True, sha256="next",
                              new=old.np.arange(8) >= 4)
        with patch.object(old.state, "predict", wraps=old.state.predict) as predict:
            fleet, control, audit = control_v35.observe(model, t, metrics)
            predict.assert_called_once()
        self.assertEqual(audit["pair"], [33, 35])
        rejected = [dict(choice="A11", train="next", steps=1, accepted=False)]
        opts, obs = old.drift.menu(model.meta, "next", metrics, rejected, 2, 4, control=35)
        obs.update(lean=True, typed=True, clock=True, word=True, robust=True, voluntary=True,
                   fleet=fleet, control=control, reject={"reason": "validation"})
        payload = json.loads(selector.transfer_messages(obs)[0]["content"])
        self.assertNotIn("pace", payload["choices"])
        self.assertEqual(payload["retry"], ["pace"])
        self.assertIn("cold", payload)
        self.assertEqual(control["model"], "scale")
        self.assertEqual(h["spec"], choices["A12"])
        with self.assertRaises(ValueError):
            control_v35.observe(model, dict(t), metrics)

    def test_novelty_limit(self):
        import cold_v35
        p = old.np.zeros((4, 19))
        p[:, 4] = .9
        p[:, 6] = [1, 1, 1, 0]
        p[:, 8] = [0., .5, 1., 0.]
        p[:, 18] = .5
        h = dict(scale={}, max_rul=100.)
        base = old.np.full(4, 50.)
        old.np.testing.assert_allclose(cold_v35.cold(h, p, base), [54., 53., 50., 50.])
        old.np.testing.assert_array_equal(cold_v35.cold(dict(h, posterior=[]), p, base), base)

    def test_hold_is_a_live_call(self):
        for task in "ABC":
            obs = dict(lean=True, word=True, signal="hold", task=task, choices={"A8": None})
            reply = SimpleNamespace(text="hold", response={}, call_id="ok")
            calls = []
            rnd = SimpleNamespace(max_output_tokens=40, model=lambda *a, **kw: reply)
            self.assertEqual(selector.choose(rnd, obs, calls), ("A8", None))
            self.assertEqual(len(calls), 1)
            self.assertEqual(calls[0]["observation"], dict(task=task, choices=["hold"]))
            with self.assertRaises(ValueError):
                selector.transfer_messages(dict(obs, choices={"A0": {}, "A8": None}))


if __name__ == "__main__":
    main()
