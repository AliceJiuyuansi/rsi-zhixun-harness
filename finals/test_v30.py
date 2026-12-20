"""Transitively check the C input, expert and scoring contracts of v30."""
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

from test_v29 import flights, TrainingSplit, np, state, selector, drift, Model
from baselines.data import flatten
import sysid_v30 as dynamics
import response_v30 as response


def waveform():
    standard = np.array([3000., .6, 60., 480., 550., 900., 1100., 980., 1., 8., 1.,
                         12., 90., 100., 15., 2000., 8100., 1.])
    rng = np.random.default_rng(30)
    return np.asarray(standard*(1. + .02*rng.normal(size=(512, 18))), dtype="<f8")


class SystemIdentification(TestCase):
    def test_intercept_is_identical_with_and_without_training_stats(self):
        s = waveform()
        row = dict(flight_f64le=base64.b64encode(s.tobytes()).decode(), sample_count=10329)
        stats = {}
        names, train = flatten(row, extend=True, stats=stats)
        self.assertEqual(len(names), 18)
        self.assertEqual(len(train), 257)
        self.assertEqual(stats["xx"].shape, (55, 55))
        self.assertEqual(stats["xy"].shape, (55, 12))
        self.assertEqual(train, flatten(row, extend=True)[1])
        features = dynamics.observe(s, row["sample_count"])
        np.testing.assert_allclose(features, train[219:255], atol=1.e-10, rtol=0.)
        self.assertGreater(np.max(np.abs(features-dynamics.observe(s, 512))), 1.e-8)
        self.assertGreater(np.max(np.abs(features-dynamics.observe(s[::-1], 10329))), 1.e-8)
        for n in (True, 511, -1, 1024.):
            with self.assertRaises(ValueError):
                flatten(dict(row, sample_count=n), extend=True)

    def setUp(self):
        self.parent, self.train = flights()
        x = self.train["x"]
        d = np.random.default_rng(30).normal(size=(len(x), dynamics.WIDTH))
        self.x = self.train["x"] = np.column_stack((x[:, :-1], d, x[:, -1]))
        self.model = state.fit(self.parent, self.train, state.INITIAL["A6"])
        self.h = self.model.meta["signal_v5"]
        self.p = state.project(self.model, self.x[:8])

    def test_projection_pair_and_causal_prediction(self):
        other = state.fit(self.parent, self.train, state.INITIAL["A3"])
        self.assertEqual(self.h["transfer"], 30)
        self.assertNotEqual(self.h["anchor"], other.meta["signal_v5"]["anchor"])
        self.assertEqual(self.p.shape, (8, 17))
        old = state.project(other, self.x[:8])
        np.testing.assert_allclose(self.p[:, :14], old, atol=1.e-8)
        expected = state.predict(self.h, self.p)
        np.testing.assert_allclose(self.model.predict(self.x[:8]), expected, atol=1.e-8)
        with TemporaryDirectory() as temp:
            file = Path(temp)/"checkpoint.npz"
            self.model.save(file)
            loaded = Model.load(file)
            actual = [loaded.predict(r[None])[0] for r in self.x[:8][::-1]]
            np.testing.assert_allclose(actual, expected[::-1], atol=1.e-7)
        missing = self.x[:1].copy()
        missing[:, -1] = 0.
        np.testing.assert_allclose(self.model.predict(missing), self.parent.predict(missing[:, :18]))
        with self.assertRaises(ValueError):
            state.predict(self.h, old)
        with self.assertRaises(ValueError):
            response.fit(dict(self.train), [np.arange(8)])

    def test_reliable_wear_and_small_fleet_protection(self):
        p = self.p.copy()
        p[:, 1] = np.arange(8.)*max(self.h["noise"], .001)
        ref = state.health_v29.readout(self.h, p)[0]
        with patch.object(dynamics, "fuse", return_value=ref+3.):
            actual = response.cold(self.h, p)
            np.testing.assert_allclose(actual[6:], ref[6:])
            np.testing.assert_array_equal(response.cold(dict(self.h, profiles=[1, 2]), p), ref)

    def test_only_training_evidence_and_no_carry_into_long_clock(self):
        batch = TrainingSplit(x=self.p, y=self.train["y"][:8], projected=True,
                              new=np.arange(8) >= 4, sha256="next")
        audit = response.audit(self.h, batch)
        self.assertEqual(audit["pair"], [29, 30])
        self.assertEqual(audit["n"], 4)
        with self.assertRaises(ValueError):
            response.audit(self.h, dict(batch))
        e = state.evidence(self.model, batch)
        self.assertEqual(len(e), 16)
        self.assertEqual(e[-1], 0)
        obs = dict(task="C", clock=True, typed=True, choices=state.UPDATE, signal="update", fleet=e)
        body = json.loads(selector.transfer_messages(obs)[0]["content"])
        self.assertIn(body["regime"], ("resolved", "limited"))
        self.assertIn(body["bias"], ("mixed", "under", "over"))
        self.assertEqual(selector.names(obs)["A6"], "dynamic")
        child = state.fit(self.model, batch, state.UPDATE["A7"])
        h = child.meta["signal_v5"]
        self.assertIsNone(response.audit(h, batch))
        changed = self.p.copy()
        changed[:, 14:] += 100.
        np.testing.assert_array_equal(state.predict(h, changed), state.predict(h, self.p))
        self.assertNotIn("posterior", self.h)


if __name__ == "__main__":
    main()
