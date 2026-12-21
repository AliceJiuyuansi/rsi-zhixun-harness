"""CWRU two-mode discriminant, compact and single-waveform serving."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase, main
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
from test_speed_v36 import cwru, flatten
from baselines.data import CW_SCHEMA
from baselines.model import Model
from baselines.predict import predict
from evidence import TrainingSplit
import signals


class ModeChecks(TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.rows = []
        self.y = np.arange(80) % 4
        t = np.arange(1024)
        for i, label in enumerate(self.y):
            tone = 52*label + 30 + 20*((i//4) % 2)
            self.rows.append(cwru(.15*rng.normal(size=1024)+np.sin(2*np.pi*tone*t/1024)))
        self.x = np.array([flatten(row, extend=True)[1] for row in self.rows])
        self.labels = ["Normal", "Inner", "Ball", "Outer"]
        self.starter = Model("classification", CW_SCHEMA, self.labels, self.x[:, :6], self.y)
        self.starter.meta["profile"] = "A"

    def fit(self, x, y):
        data = TrainingSplit(x=x, y=y, sha256="training")
        return signals.fit(self.starter, data, signals.PLANS["A"]["A0"])

    def test_served_modes(self):
        model = self.fit(self.x, self.y)
        self.assertIn("modes", model.meta["signal_v5"])
        self.assertNotIn("signal_v5", self.starter.meta)
        with TemporaryDirectory() as temp:
            file = Path(temp)/"model.npz"
            model.save(file)
            restored = Model.load(file)
        batch = model.predict(self.x)
        for i, item in enumerate(self.rows):
            outputs = predict(restored, item)["outputs"]
            score = [r["score"] for r in outputs]
            self.assertEqual([r["label"] for r in outputs], self.labels)
            self.assertEqual(score, restored.predict(self.x[i:i+1])[0].tolist())
            np.testing.assert_allclose(score, batch[i], rtol=0, atol=1.e-12)
        self.assertTrue((batch.argmax(1) == self.y).all())

    def test_insufficient_or_identical_modes(self):
        small = self.fit(self.x[:24], self.y[:24])
        self.assertNotIn("modes", small.meta["signal_v5"])
        m = self.fit(np.repeat(self.x[:1], len(self.x), axis=0), self.y)
        self.assertTrue(np.isfinite(m.predict(self.x)).all())


if __name__ == "__main__":
    main()
