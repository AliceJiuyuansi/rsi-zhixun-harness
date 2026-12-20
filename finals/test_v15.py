"""Forward stress cannot fit on validation rows or inspect future releases."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest

from test_v13 import head, rows, adaptation, drift, selector, np
import forward_gate


class TestV15(unittest.TestCase):
    def setUp(self):
        self.h = dict(head(), revision=14, train="old")
        self.train = rows([67., 65., 63., 61., 22.])
        self.train["new"][-1] = False
        self.base = dict(rmse=5., fresh_rmse=5., historic_rmse=5., worst_loss=8., fresh_n=1)
        self.improved = dict(rmse=4., fresh_rmse=3., historic_rmse=4., worst_loss=6.)

    def test_legal_voluntary_choice_and_safe_fallback(self):
        for task in "BC":
            for h in ({}, self.h):
                opts, obs = drift.menu(dict(profile=task, signal_v5=h), "next", self.base, [], 1, 4)
                # Match the live C cold-menu namespace introduced after v15.
                if task == "C" and not h:
                    obs.update(typed=True)
                self.assertIn("A8", opts)
                self.assertGreater(len(opts), 1)
                for raw, valid in [('{"choice":"hold"}', True), ('{"choice":"skip"}', False)]:
                    requests, calls = [], []
                    def respond(messages, **kwargs):
                        requests.append(messages)
                        return SimpleNamespace(call_id="test", response={}, text=raw)
                    rnd = SimpleNamespace(model=respond, max_output_tokens=40)
                    pick, reason = selector.choose(rnd, dict(obs, voluntary=True), calls)
                    self.assertEqual(pick, "A8")
                    self.assertEqual(reason is None, valid)
                    self.assertEqual(len(requests), 1)
                    self.assertIsNone(json.loads(requests[0][1]["content"])["choices"]["hold"])

    def test_scope_and_order(self):
        before = forward_gate.forecast("C", self.h, self.train)
        self.assertRaises(ValueError, forward_gate.forecast, "C", self.h, dict(self.train))
        self.train["y"][-1] = 999.
        for field in ["x", "y", "new"]:
            self.train[field] = self.train[field][::-1]
        self.assertEqual(before, forward_gate.forecast("C", self.h, self.train))
        self.assertLessEqual(before["stress"], before["forward"])
        self.assertLessEqual(before["forward"], before["residual"])

    def test_validation_alone_cannot_authorize_raising_rul(self):
        data = rows([75., 71., 67., 63.])
        data["x"][:, 2] = 65
        parent = SimpleNamespace(meta=dict(signal_v5=self.h))
        child = deepcopy(parent)
        adaptation.calibrate("C", child.meta["signal_v5"], data, drift.updates("C", self.h, 4)["A2"])
        report = forward_gate.assess("C", parent, child, data, self.base, self.improved)
        self.assertTrue(report["validation"])
        self.assertFalse(report["passed"])
        self.assertEqual(report["reason"], "forward_risk")
        bad = forward_gate.assess("C", parent, child, data, self.improved, self.base)
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["reason"], "validation")
        self.assertNotIn("bank", self.h)

    def test_local_preserves_parent_off_support(self):
        t = rows([20., 18., 16., 14.])
        t["x"][:] = [22., 0., 21.]
        x = np.array([[22., 0., 21.], [75., 0., 73.], [22., .4, 21.]])
        before = adaptation.predict("C", self.h, x)
        adaptation.calibrate("C", self.h, t, drift.ADAPT["C"]["A7"])
        self.assertEqual(self.h["bank"][-1]["mode"], "local")
        after = adaptation.predict("C", json.loads(json.dumps(self.h)), x)
        self.assertLess(after[0], before[0])
        np.testing.assert_allclose(after[1:], before[1:])


if __name__ == "__main__":
    unittest.main()
