"""Regression tests for the deployable C estimator and compact action protocol."""
from copy import deepcopy
from itertools import product
import json
from types import SimpleNamespace
import unittest

from test_v13 import adaptation, drift, head, np, rows, selector
import wear


class TestWindow(unittest.TestCase):
    def setUp(self):
        self.base = dict(head(), plateau=True, transfer=9, revision=14, train="prev")
        self.data = rows([62, 59, 56, 53, 10])
        self.data["new"][-1] = False
        self.plans = drift.updates("C", self.base, 4)

    def update(self, h, key="A7"):
        result = deepcopy(h)
        adaptation.calibrate("C", result, self.data, self.plans[key])
        return result

    def test_only_new_training(self):
        h = self.update(self.base)
        self.assertEqual(h["bank"][0]["mode"], "window")
        self.assertEqual(h["bank"][0]["span"], 15.)
        self.data["y"][-1] = 5000.
        self.assertEqual(self.update(self.base), h)
        self.assertRaises(ValueError, wear.window, self.base, dict(self.data), {}, 1.)
        self.assertNotIn("bank", self.base)
        self.data["y"][:4] = 0.
        self.assertNotEqual(self.update(self.base)["bank"][-1].get("mode"), "window")

    def test_all_two_step_transitions(self):
        x = np.array([[66., -.012, 58.], [16., .02, 17.], [22., .003, 22.]])
        for first, second in product(self.plans, repeat=2):
            h = self.update(self.update(self.base, first), second)
            batch = adaptation.predict("C", h, x)
            singles = [adaptation.predict("C", h, row[None])[0] for row in x]
            np.testing.assert_allclose(singles, batch)
            self.assertTrue(np.all(np.isfinite(batch) & (batch >= 0)))

    def test_readout_is_local(self):
        h = self.update(self.base)
        x = np.array([[65., -.012, 58.], [65., .1, 58.]])
        full = adaptation.predict("C", h, x)
        self.assertEqual(full[1], 58.)
        h["bank"][-1]["gain"] = .3
        np.testing.assert_allclose(adaptation.predict("C", h, x), 58.+.3*(full-58.))
        self.assertLess(full[0], 58.)

    def test_choices(self):
        obs = dict(task="C", signal="update", compact=True, voluntary=True,
                   choices=dict(self.plans, A8=None), cohort=[60, 12, -.01, .008],
                   parent_error=[-5., .75], train_error=[-6., .75], new=4)
        messages = selector.transfer_messages(obs)
        payload = json.loads(messages[-1]["content"])
        self.assertEqual(set(payload["choices"]), {"shift","blend","envelope","pace","hold"})
        self.assertEqual(payload["残差"], [-5., .75])
        calls = []
        rnd = SimpleNamespace(max_output_tokens=40, model=lambda *a, **kw:
                             SimpleNamespace(call_id="test", text='{"choice":"oops"}', response={}))
        self.assertEqual(selector.choose(rnd, obs, calls)[0], "A8")
        self.assertTrue(calls[0]["fallback"])


if __name__ == "__main__":
    unittest.main()
