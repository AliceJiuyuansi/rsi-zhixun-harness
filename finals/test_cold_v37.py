"""Synthetic per-flight dispatch and bounded cold corrections."""
import sys
from pathlib import Path
from unittest import TestCase, main

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
import cold_v37


class ColdRoutes(TestCase):
    def setUp(self):
        self.h = dict(max_rul=95., typical=75., scatter=10., profiles=[1, 2, 3],
                      independent=dict(slope=6.))
        self.p = p = np.zeros((6, 21))
        p[:, [0, 1, 4, 6, 9, 16, 18]] = [65., .02, .85, 1., 1., 61., 58.]
        p[0, 18] = 80.
        p[1, [7, 9]] = [5., -1.]
        p[2, 8] = 1.
        p[3, 4] = .30
        p[4, 6] = 0.
        p[5, 9] = -1.
        self.base = np.full(len(p), 70.)

    def test_regimes_are_local(self):
        pred = cold_v37.predict(self.h, self.p, self.base)
        self.assertGreater(pred[0], self.base[0])
        self.assertLess(pred[1], pred[2])
        self.assertLess(pred[5], pred[2])
        np.testing.assert_array_equal(pred[2:5], self.base[2:5])
        for i in reversed(range(len(pred))):
            one = cold_v37.predict(self.h, self.p[i:i+1], self.base[i:i+1])
            self.assertEqual(one[0], pred[i])

    def test_bounds_and_bypass(self):
        for h in (dict(self.h, posterior={}), dict(self.h, profiles=[1, 2])):
            np.testing.assert_array_equal(self.base, cold_v37.predict(h, self.p, self.base))
        self.p[:, 1] = -1.e6
        pred = cold_v37.predict(self.h, self.p, self.base)
        self.assertLessEqual(np.max(abs(pred-self.base)), self.h["scatter"])


if __name__ == "__main__":
    main()
