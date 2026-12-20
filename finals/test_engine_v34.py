"""Independent C cold-head regression tests on synthetic v4 flights."""
import json
from unittest import TestCase, main

import test_v33 as fixture
from test_v30 import Model, TrainingSplit, drift, np, state
from baselines.predict import predict
import engine_v34 as engine


class EquipmentEvidence(TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Innovation.setUpClass()
        sample = fixture.Innovation
        cls.train, cls.x, cls.inputs = sample.train, sample.x, sample.inputs
        cls.h, cls.p = sample.h, sample.p
        paths = fixture.flatten(cls.inputs[0], extend=True)[0]
        parent = Model("regression", paths, [], cls.train["x"][:, :18], cls.train["y"])
        parent.meta["profile"] = "C"
        cls.models = [state.fit(parent, cls.train, state.COLD[key]) for key in ("A9", "A10", "A11")]

    def test_train_boundary_and_checkpoint(self):
        groups = state.sections(self.train["y"])
        for model in self.models:
            head = model.meta["signal_v5"]
            for bad in (dict(self.train), TrainingSplit(self.train, projected=True)):
                with self.assertRaises(ValueError):
                    engine.fit(head, bad, groups)
            encoded = json.dumps(head["engine"], allow_nan=False)
            self.assertEqual(json.loads(encoded), head["engine"])
            self.assertEqual(head["engine"]["params"], list(engine.PARAMETERS[head["spec"]["engine"]]))

    def test_sensitivity_reduces_gain(self):
        p = self.p.copy()
        p[:, 4] = .99
        p[:, 6] = 1.
        for params in engine.PARAMETERS.values():
            a = engine._adjust(p, np.full(len(p), 100.), np.zeros(len(p)), params)
            b = engine._adjust(p, np.full(len(p), 100.), np.full(len(p), 30.), params)
            self.assertTrue(np.all(a > b))
            self.assertTrue(np.all(a[:, 0] <= params[5]*params[6]))
            self.assertTrue(np.all(a[:, 1] <= 1.))

    def test_cold_evidence_is_row_local(self):
        variants = []
        for model in self.models:
            head = model.meta["signal_v5"]
            block = engine.project(head, self.x, self.p)
            rows = np.vstack([engine.project(head, u[None], v[None])
                              for u, v in zip(self.x, self.p, strict=True)])
            np.testing.assert_allclose(rows, block, rtol=0., atol=1.e-8)
            self.assertEqual(block.shape, (len(self.x), engine.WIDTH))
            variants.append(block)
        for i in range(len(variants)):
            for j in range(i):
                self.assertFalse(np.allclose(variants[i], variants[j]))

    def test_dormant_for_invalid_or_updated_profiles(self):
        base = state.predict(self.h, self.p)
        np.testing.assert_array_equal(engine.cold(self.h, self.p, base), base)
        invalid = self.p.copy()
        invalid[:, 6] = 0.
        for model in self.models:
            h = model.meta["signal_v5"]
            self.assertTrue((engine.project(h, self.x, invalid) == 0.).all())
            p = np.column_stack((self.p, np.ones((len(base), engine.WIDTH))))
            np.testing.assert_array_equal(engine.cold(dict(h, posterior={}), p, base), base)

    def test_deployed_validation_for_each_strategy(self):
        for model in self.models:
            cached = drift.project(model, self.x, serving=True)
            forecast = np.array([predict(model, row)["outputs"]["value"] for row in self.inputs])
            np.testing.assert_allclose(drift.corrected(model.meta, cached), forecast, atol=1.e-8, rtol=0.)


if __name__ == "__main__":
    main()
