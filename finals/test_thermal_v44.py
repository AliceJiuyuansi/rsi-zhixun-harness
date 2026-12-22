"""First-release dynamic discrepancies are relative and bounded per engine."""
from copy import deepcopy
from unittest import TestCase, main

import test_local_v43 as fixture
from test_v34 import np
import update_v39 as update


class ThermalChange(TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.LocalDistance.setUpClass()
        cls.case = fixture.LocalDistance()

    def test_thermal_discrepancy_is_local_and_bounded(self):
        x, h = self.case.fit(err=0.)
        info = h["renewal"]
        self.assertEqual(info["mismatch43"], 0.)
        self.assertEqual(info["weak44"], 1.)
        h["max_rul"] = 100.
        p = np.repeat(x[:1], 3, axis=0)
        p[:, 4] = .9
        p[:, 33] = info["thermal44"] + np.array([-7., 0., 7.])
        target, weight = update.forecast(h, p, info)
        np.testing.assert_allclose(target-target[1], [-2., 0., 2.])
        tilted = deepcopy(info)
        tilted["thermal44"] += 5.
        p[:, 33] += 5.
        np.testing.assert_allclose(update.forecast(h, p, tilted), (target, weight))

    def test_strong_identity_change_with_unstable_vote(self):
        x, h = self.case.fit(err=0.)
        info = h["renewal"]
        p = np.repeat(x[:1], 3, axis=0)
        p[:, 4] = .9
        p[1, 9] = 1.
        p[2, 21] += 12.
        _, weight = update.forecast(h, p, info)
        self.assertAlmostEqual(weight[0], weight[1])
        self.assertGreater(weight[0], weight[2])
        self.assertNotIn("thermal44", self.case.fit(transfer=0.)[1]["renewal"])


if __name__ == "__main__":
    main()
