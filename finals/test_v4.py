"""Protocol checks for C menus and exact baseline parity. No remote calls."""
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import choices
import decision
import evidence
import experiments
import selector
import task_c
from baselines.model import Model


class PolicyTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(96, 18))
        y = 10 + 2 * x[:, 1]
        paths = [str(i) for i in range(18)]
        self.train = evidence.TrainingSplit(x=x[:72], y=y[:72], paths=paths)
        self.val = dict(x=x[72:], y=y[72:], paths=paths)
        self.m = Model("regression", paths, [], x[:72], y[:72], hidden=12, batch_size=32)
        self.m.meta["profile"] = "C"

    def menu(self, failures, parent="p"):
        t, v, m = self.train, self.val, self.m
        opts = choices.menu(m, len(t["y"]), 0)
        obs = selector.state(m, t, v, [], 5, 0, opts)
        h = [dict(outcome="hold", steps=12, gain_vs_parent=-0.1, parent="p", accepted=False,
                  choice=k, train="old", projection="different", metric=123456, bias=1) for k in failures]
        return task_c.configure(m, t, opts, obs, h, parent)

    def test_memory_does_not_transfer_absolute_scores(self):
        _, obs = self.menu(["A0", "P8"])
        self.assertEqual(obs["c_policy"]["parent_rejections"], 2)
        self.assertNotIn("123456", json.dumps(obs))
        self.assertNotIn("P8", obs["choices"])
        self.assertEqual(obs["history"], [])
        _, new = self.menu(["A0", "P8"], "new")
        self.assertEqual(new["c_policy"]["parent_rejections"], 0)
        self.assertIn("P8", new["choices"])

    def test_recovery_and_fallback(self):
        for failed in (["A0"], ["P8"], ["P8", "D1"], ["P8", "D1", "L1"]):
            opts, obs = self.menu(failed)
            self.assertLessEqual(len(obs["choices"]), 3)
            self.assertNotIn(failed[-1], obs["choices"])
            reply = SimpleNamespace(text='{"choice":"A0"}', call_id="test", response={})
            calls = []
            action, reason = selector.choose(SimpleNamespace(max_output_tokens=40,
                    model=lambda *args, **kw: reply), obs, calls)
            self.assertTrue(reason)
            self.assertIn(action, obs["choices"])
            self.assertEqual(action, calls[0]["choice"])
            self.assertIsNotNone(opts[action])

    def test_plain_matches_original(self):
        opts, obs = self.menu([])
        spec = opts["P8"]
        ref, _ = experiments.fit_trial(self.m, self.train, spec)
        child, result = task_c.trial(self.m, self.train, self.val, spec, lambda: False)
        self.assertEqual(self.m.meta["steps"], 0)
        self.assertEqual(child.meta, ref.meta)
        for k in ref.params:
            np.testing.assert_array_equal(child.params[k], ref.params[k])
        self.assertEqual(result["steps"], obs["choices"]["P8"]["steps"])

    def test_bias_and_low_rate_are_train_only(self):
        opts, obs = self.menu(["P8"])
        for k in ("L1", "D1"):
            with self.assertRaises(ValueError):
                task_c.trial(self.m, self.val, self.train, opts[k], lambda: False)
            child, result = task_c.trial(self.m, self.train, self.val, opts[k], lambda: False)
            self.assertGreater(result["steps"], 0)
            self.assertLessEqual(result["steps"], obs["choices"][k]["steps"])
            self.assertEqual(self.m.meta["steps"], 0)
            with self.assertRaises(TimeoutError):
                task_c.trial(self.m, self.train, self.val, opts[k], lambda: True)


if __name__ == "__main__":
    unittest.main()
