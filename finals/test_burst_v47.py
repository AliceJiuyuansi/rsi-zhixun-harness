"""A waveform expert selection, parity, sparse fits and measured diagnostics."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
import a_fast
import signals
from baselines.model import Model
from baselines.predict import predict
from test_speed_v36 import cwru, flatten
from baselines.data import CW_SCHEMA
from evidence import TrainingSplit


class BurstChecks(unittest.TestCase):
    def test_modulation_and_protection(self):
        t = 2*np.pi*np.arange(1024)/1024
        pulse = np.maximum(0., np.cos(np.outer([13.5, 9.], t)))**5
        x = np.sin(290*t)*pulse
        x -= x.mean(1, keepdims=True)
        z = signals.burst(x*x)
        np.testing.assert_allclose(z, signals.burst(16*x*x), atol=1.e-12)
        self.assertGreater(z[0, -1], 30.)
        self.assertLess(z[1, -1], 30.)
        q = dict(projection=np.zeros((signals.BURST-1, 4)), offset=np.zeros(4), distinct=True)
        orders = dict(race=[1, 2, 3], separation=1., burst47=q)
        features = z[[0, 1, 0, 0, 0]]
        features[-1, 47] = 3.
        base = np.eye(4)[[3, 3, 2, 0, 3]]
        pred = signals.mix_burst(base, features, orders)
        np.testing.assert_array_equal(pred.argmax(1), [1, 3, 2, 0, 3])
        q["offset"][2] = 1.
        self.assertFalse(signals.burst_check(z, q)[1].any())

    def test_missing_labels(self):
        z = np.ones((32, signals.BURST))
        for y in (np.ones(32), np.arange(32) % 4):
            self.assertIsNone(signals._fit_burst(z, y, [1, 2, 3]))

    def test_replay(self):
        rng = np.random.default_rng(47)
        t = 2*np.pi*np.arange(1024)/1024
        y = np.arange(128) % 4
        rows = []
        for i, label in enumerate(y):
            carrier = 42*label+75
            tone = np.sin(carrier*t)
            pulse = np.maximum(0., np.cos((13.5 if label == 1 else 9.)*t+rng.uniform(0, 6)))**6
            rows.append(cwru(.03*rng.normal(size=1024)+tone*(pulse if i % 8 < 4 else 1)))
        x = np.array([flatten(row, extend="burst47")[1] for row in rows])
        legacy = np.array([flatten(row, extend=True)[1] for row in rows])
        labels = ["Normal", "Inner", "Ball", "Outer"]
        parent = Model("classification", CW_SCHEMA, labels, x[:, :6], y)
        parent.meta["profile"] = "A"
        model = signals.fit(parent, TrainingSplit(x=x, y=y, sha256="training"), signals.PLANS["A"]["A0"])
        self.assertIn("burst47", model.meta["signal_v5"]["orders"])
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"model.npz"
            model.save(path)
            restored = Model.load(path)
        expected = model.predict(x)
        served = [[row["score"] for row in predict(restored, inputs)["outputs"]] for inputs in rows]
        np.testing.assert_allclose(served, expected, atol=1.e-12, rtol=0)
        self.assertTrue(np.isfinite(restored.predict(legacy)).all())
        audit = a_fast._race_audit(model.meta, [(v, labels[k]) for v, k in zip(x, y)])
        self.assertEqual(sum(audit["inner_as"].values()), 32)
        self.assertEqual(audit["layer"], "burst47")
        self.assertLessEqual(audit["no_evidence"], audit["previous_inner_as_outer"])


if __name__ == "__main__":
    unittest.main()
