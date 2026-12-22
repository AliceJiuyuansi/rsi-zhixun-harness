"""C release-clock tests with on-device pressure and two wear readings."""
from copy import deepcopy
import json
from unittest import TestCase, main
from unittest.mock import patch

import test_cadence_v46 as fixture
from test_v34 import np, TrainingSplit, state
import update_v39 as update


class IntervalClock(TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Cadence.setUpClass()
        cls.case = fixture.Cadence().case

    def prepare(self, order=slice(None)):
        x, _ = self.case.fit(err=0.)
        noise = max(.001, self.case.model.meta["signal_v5"]["noise"])
        x[:, 1] = noise*np.array([1.1, 1.9, 2.3, 2.6])
        x[:, 32] = x[:, 1]/noise
        x[:, 17] = [-.1, .2, .3, -.4]
        y = np.array([74., 72., 69., 68.])
        train = TrainingSplit(x=x[order], y=y[order], projected=True,
                              sha256="release", new=np.ones(4, dtype=bool))
        with patch("device_state.predict", return_value=train["y"]):
            h = state.fit(self.case.model, train, update.SPECS["A15"]).meta["signal_v5"]
        h = json.loads(json.dumps(h, allow_nan=False))
        p = np.repeat(x[-1:], 3, axis=0)
        p[:, 4] = .9
        p[:, 17] = 0.
        p[:, 1] = noise*np.array([2., 5., 11.])
        return p, h, x, y

    def test_offset_and_mass_use_training_release(self):
        _, h, x, y = self.prepare()
        info = h["renewal"]
        fitted = info["interval47"]
        self.assertAlmostEqual(np.exp(fitted["log_mass"]).sum(), 1.)
        noise = max(.001, h["noise"])
        rate = h["kappa"]/fitted["span"]
        residual = (x[:, 1]-np.exp(-rate*y))/noise-.2*x[:, 17]
        cycles = np.arange(int(y.min())-1, -1, -1)
        np.testing.assert_allclose(fitted["expected"], np.exp(-rate*cycles)/noise+residual.mean())

    def test_bounded_per_sample_delta_and_audit(self):
        p, h, _, y = self.prepare()
        # Isolate the ver47 interval readout from newer layers.
        h["renewal"].pop("progress48", None)
        r = h["renewal"]
        old = {k: v for k, v in r.items() if k != "interval47"}
        current, support = update.forecast(h, p, r)
        previous, old_support = update.forecast(h, p, old)
        np.testing.assert_array_equal(support, old_support)
        self.assertGreater(np.ptp(current-previous), .01)
        self.assertLessEqual(np.abs(current-previous).max(), 4.5)
        self.assertEqual(update.compare_readout(h, p, y[:3])["component"], "interval47")

    def test_release_and_prediction_order(self):
        p, h, _, _ = self.prepare()
        _, other, _, _ = self.prepare([3, 1, 0, 2])
        before = deepcopy(h)
        ref = np.array(update.forecast(h, p, h["renewal"]))
        np.testing.assert_allclose(ref, update.forecast(other, p, other["renewal"]))
        for i in range(len(p)):
            one = update.forecast(h, p[i:i+1], h["renewal"])
            np.testing.assert_allclose(ref[:, i:i+1], one)
        self.assertEqual(before, h)

    def test_disagreeing_wear_keeps_cadence(self):
        _, _, info = fixture.Cadence().prepare()
        self.assertIn("cadence46", info)
        self.assertNotIn("interval47", info)


if __name__ == "__main__":
    main()
