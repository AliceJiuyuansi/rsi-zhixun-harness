"""The first-release C distance adapts to training scatter, not query order."""
from copy import deepcopy
import json
from unittest import TestCase, main
from unittest.mock import patch

import test_v38 as fixture
from test_v34 import TrainingSplit, state, np
import update_v39 as update


class LocalDistance(TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Controller38.setUpClass()
        cls.model = fixture.Controller38.clock
        cls.train = fixture.Controller38.train

    def fit(self, err=10., transfer=1.):
        x = state.project(self.model, self.train["x"][:4])
        x[:, 8] = transfer
        x[:, [1, 2, 7, 9]] = [.01, 1., 0., 0.]
        x[:, 6] = 1.
        x[:, 20:32] = 0.
        x[:, 20] = [-4., -2., 2., 4.]
        t = TrainingSplit(x=x, y=np.array([75., 71., 69., 68.]), projected=True,
                          sha256="local", new=np.ones(4, dtype=bool))
        with patch("device_state.predict", return_value=t["y"]+err):
            h = state.fit(self.model, t, update.SPECS["A15"]).meta["signal_v5"]
        return x, json.loads(json.dumps(h, allow_nan=False))

    def test_precision(self):
        x, h = self.fit()
        sig = x[:, 20:32]
        centered = sig - sig.mean(0)
        info = h["renewal"]
        root = np.asarray(info["projection43"])
        prec = np.eye(12)-root@root.T
        ref = np.linalg.inv(np.eye(12)+2.*centered.T@centered/len(x))
        np.testing.assert_allclose(prec, ref, atol=1.e-10)
        self.assertAlmostEqual(info["effective43"], np.trace(ref))
        self.assertLess(root.size, prec.size)

    def test_adaptive_support(self):
        x, h = self.fit()
        p = np.repeat(x[:1], 3, axis=0)
        p[:, 4] = .85
        p[:, 20:] = 0.
        p[0, 20], p[1, 21] = 10., 10.
        p[2, 6] = 0.
        info = h["renewal"]
        prior = deepcopy(info)
        y, w = update.forecast(h, p, info)
        self.assertGreater(w[0], w[1])
        self.assertEqual(w[2], 0.)
        np.testing.assert_allclose((y, w), np.array(update.forecast(h, p[::-1], info))[:, ::-1])
        self.assertEqual(info, prior)

    def test_reserve_under_overprediction(self):
        _, high = self.fit()
        _, low = self.fit(err=-10.)
        _, regular = self.fit(transfer=0.)
        self.assertLess(high["renewal"]["coverage43"], low["renewal"]["coverage43"])
        self.assertEqual(regular["renewal"]["mismatch43"], 0.)
        self.assertEqual(regular["renewal"]["coverage43"], 1.)


if __name__ == "__main__":
    main()
