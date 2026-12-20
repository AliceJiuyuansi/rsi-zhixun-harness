"""Check sample quality, selectivity and readout isolation."""
from copy import deepcopy
from unittest import TestCase, main

import test_renew_v36 as fixtures
from test_v30 import state, np
import renew_v37 as arrival


class Reliability(TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.Arrival.setUpClass()
        cls.fixture = fixtures.Arrival()

    def test_only_valid_new_training_records(self):
        split = self.fixture.release()
        child = state.fit(self.fixture.model, split, arrival.SPECS["A14"])
        h = child.meta["signal_v5"]
        old = deepcopy(h["posterior"])
        arrival.prepare(self.fixture.model, child, split, arrival.SPECS["A14"])
        first = deepcopy(h["renewal"])
        self.assertFalse(first["sample_support"]["dense"])
        for key in ("x", "y", "new"):
            split[key] = np.concatenate([split[key], split[key][:2]])
        split["new"][-1] = False
        split["x"][-2, 6] = 0.
        split["y"][-2:] = 800.
        arrival.prepare(self.fixture.model, child, split, arrival.SPECS["A14"])
        self.assertEqual(first, h["renewal"])
        self.assertEqual(old, h["posterior"])

    def test_novel_heat_outlier_and_order_invariance(self):
        t = self.fixture.release()
        t["x"][1, [1, 7, 8]] = [.1, 5., .9]
        shift, count = arrival._profile(t["x"], t["y"], .05, .01)
        self.assertLess(count, 4.)
        self.assertTrue(-1. <= shift < 0.)
        pair = arrival._profile(t["x"][::-1], t["y"][::-1], .05, .01)
        np.testing.assert_allclose(pair, (shift, count), atol=1.e-12)


if __name__ == "__main__":
    main()
