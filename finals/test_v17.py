"""Cold-start isolation, state widths, action parsing and v4 cache safety."""
from copy import deepcopy
import base64
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_v13 import adaptation, drift, head, np, rows, selector
import cold_start
from baselines.data import read_dataset


class Guard(unittest.TestCase):
    def test_boundary(self):
        with self.assertRaises(ValueError):
            cold_start.fit_guard({}, {})
        with self.assertRaises(ValueError):
            cold_start.fit_guard({}, rows([1., 2.]))
        self.assertIsNone(cold_start.fit_guard({}, dict_as_train()))

    def test_distinct_columns(self):
        h = dict(head(), plateau=True, revision=14, guard=True)
        x = np.array([[60., -.01, 55., 49.], [29., .01, 28., 24.]])
        np.testing.assert_array_equal(adaptation.predict("C", h, x), x[:, 3])
        for action, spec in drift.updates("C", h, 4).items():
            trained = deepcopy(h)
            t = rows([63., 59., 55., 51.])
            t["x"] = np.column_stack((t["x"], [57., 56., 55., 54.]))
            adaptation.calibrate("C", trained, t, spec)
            result = adaptation.predict("C", trained, x)
            np.testing.assert_allclose(result, adaptation.predict("C", trained, x[:, :3]))
            changed = x.copy()
            changed[:, 3] += 20
            np.testing.assert_allclose(result, adaptation.predict("C", trained, changed))
            if action == "A7":
                self.assertEqual(trained["bank"][-1]["mode"], "window")
                self.assertAlmostEqual(trained["bank"][-1]["signed"], -.95)

    def test_bounds_batch_single_and_missing(self):
        x = np.ones((4, 35))
        x[-1] = 0.
        h = dict(max_rul=90., guard=dict(coef=np.zeros((2,9)), scale=np.ones(9), spread=np.ones(2)))
        args = [x, np.zeros((4, 2)), np.array([65., 70., 21., 70.]), np.zeros(4),
                np.array([54., 55., 20., 59.]), np.array([72., 73., 21., 77.])]
        with patch.object(cold_start, "_gas", side_effect=lambda h, gas: np.zeros((len(gas),9))):
            result = cold_start.protect(h, *args)
            self.assertTrue(np.all(result[:2] <= args[4][:2] + 2.))
            np.testing.assert_array_equal(result[2:], args[-1][2:])
            for i in range(4):
                self.assertAlmostEqual(cold_start.protect(h, *(a[i:i+1] for a in args))[0], result[i])

    def test_parse_and_receipt(self):
        obs = dict(task="C", signal="init", val=15., compact=True, word=True,
                   choices={"A7": {"gamma":5.}, "A8": None}, voluntary=True)
        for raw, expected in [("fusion", "A7"), ('{"choice":"fusion"}', "A7"), ("hold", "A8"),
                              ("thermal", "A8"), ("fusion\nhold", "A8")]:
            calls = []
            rnd = SimpleNamespace(max_output_tokens=40, model=lambda *a, **kw:
                                  SimpleNamespace(call_id="reply", text=raw, response={}))
            key, why = selector.choose(rnd, obs, calls)
            self.assertEqual(key, expected)
            self.assertEqual(bool(why), raw in ("thermal", "fusion\nhold"))
            self.assertEqual(calls[0]["observation"]["choices"], ["fusion","hold"])
            self.assertEqual(calls[0]["raw"], raw)

    def test_unobserved_class(self):
        obs = dict(task="A", signal="init", val=.8, compact=True, word=True,
                   recall=[1., 0., None, .5551], choices={"A0": {"ridge":10.}, "A8": None})
        payload = json.loads(selector.transfer_messages(obs)[-1]["content"])
        self.assertEqual(payload["recall"], [1., 0., None, .56])
        self.assertEqual(payload["choices"], ["balanced", "hold"])

    def test_cache_and_malformed_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            p, cache = Path(tmp)/"a", Path(tmp)/"cache.npz"
            def load():
                return read_dataset(p, "classification", ["a"], paths, extend=True, cache=cache)
            row = dict(answer="a", id="x", inputs=dict(cwru_f64le=base64.b64encode(
                       np.arange(1024,dtype="<f8").tobytes()).decode()))
            paths = None
            p.write_text(selector.dump(row)+"\n")
            fresh = load()
            paths = fresh["paths"]
            saved = load()
            self.assertEqual(saved["cache_hits"], 1)
            np.testing.assert_array_equal(saved["x"],fresh["x"])
            row["inputs"]["cwru_f64le"] = "bad"
            p.write_text(json.dumps(row))
            with self.assertRaises(ValueError):
                load()


def dict_as_train():
    from evidence import TrainingSplit
    return TrainingSplit(projected=False, y=np.arange(10.))


if __name__ == "__main__":
    unittest.main()
