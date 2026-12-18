"""Test the v14 decision boundary without calling a model service."""
from copy import deepcopy
import json
import unittest
from test_v13 import head, rows, adaptation, drift, selector, np


class TestV14(unittest.TestCase):
    def test_scope(self):
        h = dict(head(), revision=14)
        self.assertEqual(drift.updates("C", h, 3), drift.ADAPT["C"])
        self.assertEqual(drift.updates("C", head(), 4), drift.ADAPT["C"])
        self.assertEqual(drift.updates("B", h, 5), drift.ADAPT["B"])
        self.assertEqual(set(drift.updates("C", h, 4)), {"A0", "A2", "A7", "A3"})

    def test_calibration_and_reload(self):
        h = dict(head(), revision=14)
        t = rows([60, 57, 54, 51, 47])
        t["new"][-1] = False
        x = np.array([[65., -.012, 58.], [65., .2, 58.], [15., -.012, 12.]])
        y = adaptation.predict("C", h, x)
        results = []
        for name in ["A2", "A3"]:
            spec = drift.updates("C", h, 4)[name]
            target = deepcopy(h)
            adaptation.calibrate("C", target, t, spec)
            other = deepcopy(h)
            t["y"][-1] += 30
            adaptation.calibrate("C", other, t, spec)
            self.assertEqual(other, target)
            pred = adaptation.predict("C", json.loads(json.dumps(target)), x)
            self.assertLess(pred[0], y[0])
            np.testing.assert_allclose(pred[1:], y[1:])
            results.append(pred[0])
        self.assertLess(results[1], results[0])
        for key in ["A3", "A2", "A7", "A2", "A3", "A0"]:
            adaptation.calibrate("C", h, t, drift.updates("C", h, 4)[key])
            pred = adaptation.predict("C", h, x)
            self.assertTrue(np.all((0 <= pred) & (pred <= 90)))
            self.assertLessEqual(len(h["bank"]), 4)

    def test_retry_evidence_and_filter(self):
        base = dict(fresh_rmse=10, historic_rmse=20, rmse=14)
        delta = drift.retry_delta(base, dict(fresh_rmse=8, historic_rmse=21))
        self.assertEqual(delta, [-20., 5.])
        self.assertIsNone(drift.retry_delta(base, {}))
        self.assertIsNone(drift.retry_delta(dict(base, fresh_rmse=0), base))
        hist = [dict(train="new", choice="A7", steps=1, accepted=False)]
        meta = dict(profile="C", signal_v5=dict(head(), revision=14, train="old"))
        opts, obs = drift.menu(meta, "new", base, hist, 3, 4)
        msg = selector.transfer_messages(dict(obs, rejected_delta=delta))
        body = json.loads(msg[-1]["content"])
        self.assertEqual(body["上个候选新旧误差变化%"], delta)
        self.assertEqual(set(body["choices"]), {"blend", "pace", "shift", "hold"})
        mapping = {selector.names(obs)[k]: k for k in opts}
        for method in mapping:
            self.assertEqual(selector.parse(json.dumps(dict(choice=method)), mapping), (method, None))
        self.assertIsNotNone(selector.parse('{"choice":"envelope"}', mapping)[1])


if __name__ == "__main__":
    unittest.main()
