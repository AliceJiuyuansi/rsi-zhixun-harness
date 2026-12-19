"""Fleet support, release boundaries and IMS single-call equivalence."""
import base64
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest
import zlib

from test_v13 import adaptation, drift, head, np, rows, selector
from baselines.data import flatten
from baselines.predict import predict
import fleet
from variants.lora_ver23.src import signals


class TestFleet(unittest.TestCase):
    def setUp(self):
        self.h = dict(head(), transfer=9, revision=14, plateau=True, fleet={"mode":"adaptive"})
        self.t = rows([62, 59, 56, 53, 8])
        self.t["new"][-1] = False
        self.t["x"] = np.column_stack((self.t["x"], [64, 61, 56, 53, 7]))
        self.x = np.array([[58., -.012, 58., 61.], [61., .06, 61., 63.], [24., .01, 24., 24.]])

    def make(self, h, t, key="A7"):
        child = deepcopy(h)
        adaptation.calibrate("C", child, t, drift.updates("C", h, 4)[key])
        return child

    def test_split(self):
        for fun, args in [(fleet.fit, (self.h, dict(self.t), [])),
                          (fleet.arrival, (self.h, dict(self.t))),
                          (fleet.evidence, (None, dict(self.t)))]:
            self.assertRaises(ValueError, fun, *args)
        h = self.make(self.h, self.t)
        e = fleet.evidence(None, self.t)
        self.t["y"][-1] = 1.e6
        self.assertEqual(h, self.make(self.h, self.t))
        self.assertEqual(e, fleet.evidence(None, self.t))

    def test_first_update_only(self):
        a, b = [self.make(self.h, self.t, k) for k in ("A7", "A4")]
        self.assertIn("bridge", a)
        self.assertNotIn("bridge", b)
        self.assertNotEqual(adaptation.predict("C",a,self.x)[0], adaptation.predict("C",b,self.x)[0])
        merged = self.make(a, self.t)
        self.assertNotIn("bridge", merged)
        self.assertNotIn("A4", drift.updates("C", merged, 4))
        np.testing.assert_allclose(adaptation.predict("C", merged, self.x),
                                   adaptation.predict("C", self.make(b, self.t), self.x))

    def test_unrelated_regime_and_single(self):
        h = self.make(self.h, self.t)
        result = adaptation.predict("C", h, self.x)
        self.assertEqual(result[1], self.x[1, 3])
        np.testing.assert_allclose(result, [adaptation.predict("C", h, r[None])[0] for r in self.x])
        self.assertTrue(np.all(np.isfinite(result) & (result >= 0.)))

    def test_choice_set(self):
        options = dict(signals.PLANS["C"], A8=None)
        obs = dict(task="C",signal="init",fleet=[3,80,5,4,9],choices=options,
                   compact=True,word=True,val=12.)
        body = json.loads(selector.transfer_messages(obs)[1]["content"])
        self.assertEqual(body["fleet"], obs["fleet"])
        self.assertEqual(set(body["choices"]), {"thermal","consensus","lower","fusion","hold"})
        for name in body["choices"]:
            self.assertEqual(selector.parse_method(name, body["choices"]), (name, None))
        self.assertIsNotNone(selector.parse_method("fusion lower", body["choices"])[1])

    def test_bearing(self):
        rng = np.random.default_rng(18)
        raw = rng.integers(-3000,3000,20480,dtype="<i2").view("u1").reshape(-1,2).T.copy()
        inputs = dict(ims_i16le_planes=base64.b64encode(zlib.compress(raw)).decode(),
                      rms_relative=1.7, rms_recent=1.6)
        paths, x = flatten(inputs, extend=True)
        h = dict(transfer=9, anchor="test", spec=signals.PLANS["B"]["A2"], threshold=[1., 2., 3.],
                 mean=np.zeros(128).tolist(), scale=np.ones(128).tolist(), weights=rng.normal(size=128).tolist(),
                 bias=900., max_rul=2000., tail=150., forward_half=40., bank=[
                     dict(center=.1,level=650.,radius=100.,width=.3,offset=-14.,mix=.6,target=400.)])
        model = SimpleNamespace(meta=dict(profile="B", signal_v5=h, paths=paths, task="regression"))
        a = drift.predict(model, np.asarray([x]))[0]
        self.assertAlmostEqual(predict(model, inputs)["outputs"]["value"], a, places=8)
        for bad in [None, True, "", float("nan")]:
            self.assertRaises(ValueError, predict, model, dict(inputs, rms_recent=bad))


if __name__ == "__main__":
    unittest.main()
