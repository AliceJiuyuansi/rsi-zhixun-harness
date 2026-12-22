"""v38 C decision boundaries and transition invariants."""
import json
from types import SimpleNamespace
from unittest import TestCase, main

import test_v34 as old
from test_v34 import TrainingSplit, state, drift, np, selector
import control_v35


class Controller38(TestCase):
    @classmethod
    def setUpClass(cls):
        old.Controller.setUpClass()
        cls.base, cls.train = old.Controller.base, old.Controller.train
        cls.clock = state.fit(cls.base, cls.train, state.COLD38["A16"])

    def body(self, parent, t, tried=()):
        metrics = dict(rmse=3., worst_loss=4.)
        choices, obs = drift.menu(parent.meta, t["sha256"], metrics, tried, 1, 4, control=38)
        fleet, c, audit = control_v35.observe(parent, t, metrics)
        obs.update(lean=True, typed=True, clock=True, word=True, fleet=fleet, control=c,
                   voluntary=True, robust=True, choices=choices)
        return obs, json.loads(selector.transfer_messages(obs)[0]["content"]), audit

    def test_source_and_updates(self):
        _, body, _ = self.body(self.base, self.train)
        self.assertEqual(body["choices"], ["scale", "clock", "hold"])
        self.assertIn("lag", body)
        self.assertNotIn("speed", body)
        p = state.project(self.clock, self.train["x"][:8])
        self.assertEqual(p.shape, (8, 35))
        t = TrainingSplit(x=p, y=self.train["y"][:8].copy(), projected=True,
                          sha256="next", new=np.arange(8) >= 4)
        obs, body, audit = self.body(self.clock, t)
        self.assertEqual(body["choices"], ["arrival", "rate", "hold"])
        self.assertEqual(audit["action"], ["scale", "clock"])
        self.assertIn("speed", body)
        self.assertNotIn("round", body)
        t["y"][:4] += 900.
        self.assertEqual(self.body(self.clock, t)[1], body)
        for word, label in (("arrival", "A14"), ("rate", "A15"), ("hold", "A8")):
            reply = SimpleNamespace(text=word, response={}, call_id="local")
            rnd = SimpleNamespace(model=lambda *a, **kw: reply, max_output_tokens=10)
            self.assertEqual(selector.choose(rnd, obs, []), (label, None))
        tried = [dict(choice="A15", train=t["sha256"], steps=1, accepted=False)]
        _, retry, _ = self.body(self.clock, t, tried)
        self.assertEqual(retry["choices"], ["arrival", "hold"])
        self.assertEqual(retry["retry"], ["rate"])
        child = state.fit(self.clock, t, obs["choices"]["A15"])
        h = child.meta["signal_v5"]
        self.assertEqual(set(state.menu38(h, 4)), {"A1", "A9", "A10"})
        # The new temporary expert is absent from the durable posterior.
        a = state.fit(self.clock, t, obs["choices"]["A14"])
        self.assertEqual(a.meta["signal_v5"]["posterior"], h["posterior"])
        self.assertNotIn("posterior", self.clock.meta["signal_v5"])


if __name__ == "__main__":
    main()
