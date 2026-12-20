"""Synthetic flight and streaming state checks for the C degradation model."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main

from test_v13 import np, TrainingSplit
from baselines.model import Model
import drift
import life_state
import selector
import signals


def fleet():
    rng = np.random.default_rng(24)
    y = np.concatenate([np.arange(n, -1, -1, dtype=float) for n in (27, 31, 35)])
    x = rng.normal(size=(len(y), 86))
    x[:, 73:85] = np.exp(-.15*y[:, None])*np.linspace(.4, 1., 12) + .003*x[:, 73:85]
    x[:, -1] = 1.
    condition = dict(xx=np.eye(55), xy=np.zeros((55, 12)))
    start = Model("regression", list(map(str, range(18))), [], x[:, :18], y)
    start.meta["profile"] = "C"
    return start, TrainingSplit(x=x, y=y, sha256="fleet", condition=condition)


class DeviceClock(TestCase):
    def setUp(self):
        self.start, self.train = fleet()
        self.cold = drift.fit(self.start, self.train, life_state.INITIAL["A7"])
        self.x = self.train["x"][1:24:4].copy()
        self.release = TrainingSplit(x=drift.project(self.cold, self.x),
                                     y=np.arange(27., 3., -4.), new=np.arange(6) >= 2,
                                     projected=True, sha256="release")
        self.spec = life_state.UPDATE["A7"]

    def test_training_boundary_and_duplicate_release(self):
        with self.assertRaises(ValueError):
            drift.fit(self.start, dict(self.train), life_state.INITIAL["A7"])
        with self.assertRaises(ValueError):
            life_state.fit(self.cold, dict(self.release), self.spec)
        with self.assertRaises(ValueError):
            life_state.evidence(self.cold, dict(self.release))
        original = deepcopy(self.cold.meta)
        child = drift.fit(self.cold, self.release, self.spec)
        self.assertEqual(original, self.cold.meta)
        self.assertEqual(child.meta["signal_v5"]["seen"], 4)
        with self.assertRaises(ValueError):
            drift.fit(child, self.release, self.spec)
        evidence = life_state.evidence(self.cold, self.release)
        self.release["y"][:2] += 1000.
        self.release["x"][:2] *= 10.
        self.assertEqual(evidence, life_state.evidence(self.cold, self.release))
        self.assertEqual(child.meta, drift.fit(self.cold, self.release, self.spec).meta)

    def test_validation_does_not_mutate_state(self):
        child = drift.fit(self.cold, self.release, self.spec)
        original = deepcopy((self.cold.meta, child.meta))
        val = dict(deepcopy(self.release))
        val["y"] += 50.
        drift.select_update("C", self.cold, child, self.release, drift.measure(self.cold, val), val)
        self.assertEqual(original, (self.cold.meta, child.meta))

    def test_frozen_projection_serialization_and_single_flights(self):
        for spec in life_state.UPDATE.values():
            child = drift.fit(self.cold, self.release, spec)
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/"state.npz"
                child.save(path)
                loaded = Model.load(path)
            expected = child.predict(self.x)
            self.assertTrue(np.all(np.isfinite(expected) & (expected >= 0.)))
            np.testing.assert_allclose(drift.project(loaded, self.x), self.release["x"])
            np.testing.assert_allclose(drift.corrected(loaded.meta, self.release["x"]), expected)
            perm = [4, 1, 5, 2, 0, 3]
            np.testing.assert_allclose(loaded.predict(self.x[perm]), expected[perm])
            singles = [loaded.predict(row[None])[0] for row in self.x]
            np.testing.assert_allclose(singles, expected, atol=1.e-7)

    def test_bad_gas_path_and_feature_contract(self):
        stats = {}
        raw = np.tile([1., .6, 60., 480., 550., 900., 1100., 980., 1., 8., 1.,
                       12., 90., 100., 15., 2000., 8100., 1.], (512, 1))
        features = signals.features(raw, stats)
        self.assertEqual(features.shape, (202,))
        self.assertEqual(features[-1], 1.)
        self.assertEqual(stats["xy"].shape, (55, 12))
        raw[:, 11] = 6.
        self.x = np.column_stack((self.x[:, :18], np.tile(signals.features(raw, None), (len(self.x), 1))))
        self.assertFalse(self.x[:, -1].any())
        child = drift.fit(self.cold, self.release, self.spec)
        np.testing.assert_allclose(child.predict(self.x), self.start.predict(self.x[:, :18]))
        self.release["x"] = drift.project(child, self.x)
        with self.assertRaises(ValueError):
            drift.fit(self.cold, self.release, self.spec)
        with self.assertRaises(ValueError):
            signals.features(raw[:-1], None)

    def test_candidate_menu_and_evidence(self):
        opts, obs = drift.menu(self.cold.meta, "release", dict(rmse=2.), [], 1, 4)
        obs.update(clock=True, fleet=life_state.evidence(self.cold, self.release))
        self.assertEqual(set(opts), {"A0", "A7", "A8"})
        body = json.loads(selector.transfer_messages(obs)[-1]["content"])
        self.assertEqual(set(body["choices"]), {"offset", "joint", "hold"})
        self.assertEqual(body["state"], obs["fleet"])
        child = drift.fit(self.cold, self.release, self.spec)
        opts, _ = drift.menu(child.meta, "release", dict(rmse=2.), [], 2, 4)
        self.assertEqual(opts, {"A8": None})

    def test_ab_spectrum_and_protocol(self):
        for task, size, width, method in (("A", 1024, 96, "balanced"), ("B", 20480, 128, "spectral")):
            x = signals.features(np.arange(size, dtype=float), None)
            self.assertEqual(x.shape, (width,))
            self.assertTrue(np.isfinite(x).all())
            obs = dict(task=task, signal="init", route=True, val=.4, choices=signals.PLANS[task],
                       recall=[.5, .4])
            self.assertEqual(selector.names(obs)["A0"], method)
            self.assertEqual(selector.transfer_messages(obs), selector.transfer_messages(dict(obs, clock=True)))


if __name__ == "__main__":
    main()
