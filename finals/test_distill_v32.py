"""Prediction-only C acceleration and immutable student contracts."""
import base64
from copy import deepcopy
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main

from test_v30 import flights, np, state, Model, waveform
from baselines.data import flatten
from baselines.predict import predict
import distill_v32 as student
import flight
import sysid_v30 as dynamics


def encode(s):
    return dict(flight_f64le=base64.b64encode(s.tobytes()).decode(), sample_count=10329)


class DynamicStudent(TestCase):
    def setUp(self):
        self.raw = waveform()
        self.row = encode(self.raw)
        base, tr = flights()
        x = tr["x"]
        d = np.random.default_rng(32).normal(size=(len(x), dynamics.WIDTH))
        tr["x"] = np.column_stack((x[:, :-1], d, x[:, -1]))
        base.meta["paths"] = flatten(self.row)[0]
        self.model = state.fit(base, tr, state.INITIAL["A1"])
        self.train = tr
        self.h = self.model.meta["signal_v5"]

    def test_left_associative_products_and_reduced_systems(self):
        deferred = {}
        flight.observe(self.raw, counts=10329, deferred=deferred)
        design, response = dynamics._terms(self.raw)
        np.testing.assert_array_equal(design, deferred["design"])
        np.testing.assert_array_equal(response, deferred["response"])
        full = dynamics.observe(self.raw, 10329).reshape(3, 12)
        for active in product((False, True), repeat=3):
            reduced = dynamics.observe(self.raw, 10329, active=active).reshape(3, 12)
            np.testing.assert_allclose(reduced, np.array(active)[:, None]*full,
                                       rtol=0., atol=1.e-10)
        with self.assertRaises(ValueError):
            dynamics.observe(self.raw, 1, active=(False, False, False))

    def test_gain_support_including_boundaries(self):
        h = dict(noise=1., typical=15., max_rul=99.)
        rng = np.random.default_rng(32)
        probe = np.ones((512, 17))
        probe[:, [1, 4, 7, 9]] = np.array(list(product(
            (0., 1., 1.5, 2., 3., 4., 5., 6.), (.2, .5, .7, 1.),
            (0., 4., 5., 8.), (-1., 0., .5, 1.))))
        probe[:, 14:] = rng.uniform(0., 40., (len(probe), 3))
        stripped = probe.copy()
        stripped[:, 14:] *= np.array([dynamics.active(h, row) for row in probe])
        pred = np.full(len(probe), 16.)
        np.testing.assert_array_equal(dynamics.fuse(h, probe, pred), dynamics.fuse(h, stripped, pred))

    def test_training_only_student_and_teacher_fallback(self):
        h = self.h
        with self.assertRaises(ValueError):
            student.fit(self.model, dict(self.train), [])
        self.assertIsNone(student._student(h, 1.e9, .5))
        table = student._coefficients(h["student"]["coeff"], len(h["curves"])+7)
        self.assertFalse(table.flags.writeable)
        idx = np.flatnonzero(table[:-1, -1] < .005)[0]
        s = h["student"]
        q = np.sinh(s["lo"]+(idx+.5)*s["step"])*s["scale"]
        for dist in (0., 1.3, 1.7, 2.):
            center, sd, phase, _ = student._student(h, q, dist)
            ref = student.core._population_rul(h, np.array([q]), np.array([dist]), np.array([0.]))
            np.testing.assert_allclose([center, sd, phase*h["typical"]],
                                       [ref[0][0], ref[1][0], ref[2][0]*h["typical"]],
                                       rtol=0., atol=.01)

    def test_schema_gas_path_roundtrip_and_no_query_memory(self):
        baseline = deepcopy(self.model.meta)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"engine.npz"
            self.model.save(path)
            model = Model.load(path)
        result = predict(model, self.row)["outputs"]["value"]
        self.assertTrue(np.isfinite(result))
        self.assertAlmostEqual(student.predict(model, self.row, exact=True),
                               model.predict(np.array([flatten(self.row, extend=True)[1]]))[0], places=7)
        bad = self.raw.copy()
        bad[:, 11] = 6.
        invalid = encode(bad)
        output = predict(model, invalid)["outputs"]["value"]
        self.assertAlmostEqual(output, model.predict(np.array([flatten(invalid, extend=True)[1]]))[0])
        self.assertEqual(result, predict(model, self.row)["outputs"]["value"])
        self.assertEqual(model.meta, baseline)
        with self.assertRaises(ValueError):
            predict(model, dict(self.row, sample_count=True))
        model.meta["paths"].reverse()
        with self.assertRaises(ValueError):
            predict(model, self.row)


if __name__ == "__main__":
    main()
