"""Cold C skew regularization, two-clock conflict and fail-closed paths."""
from pathlib import Path
import sys
from unittest import TestCase, main

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
import censor_v40 as model


class Consensus(TestCase):
    def setUp(self):
        self.head = dict(response38=dict(edge=-1., width=1., tail=60., noise=.01, slope=5.),
                         typical=75., scatter=10., max_rul=90., profiles=[1, 2, 3, 4], noise=.01)
        self.p = np.zeros((8, 20))
        self.p[:, [1, 2, 3, 4, 6, 7, 8, 9, 13, 14, 16, 19]] = [
            .04, .25, 9., .85, 1., -.75, 0., -.6, 60., 75., 78., 62.]
        self.base = np.full(len(self.p), 60.)

    def test_conflict_needs_evidence(self):
        p = self.p
        p[:, 8] = 1.
        p[1, 14] = 62.
        p[2, 16] = 62.
        p[3, 1] = .015
        p[4, 7] = 4.
        p[5, 9] = .3
        p[6, 9] = .95
        p[7, 6] = 0.
        before = model.steady(self.head, p, self.base)
        after = model.cold(self.head, p, self.base)
        self.assertGreater(after[0], before[0])
        self.assertGreater(after[6], before[6])
        np.testing.assert_array_equal(after[1:6], before[1:6])
        self.assertEqual(after[7], self.base[7])

    def test_fleet_pooling_and_query_independence(self):
        p = self.p
        p[1, 2] = -.25
        p[2, 4] = .45
        p[3, 9] = .98
        p[4, 1] = .01
        p[5, 8] = .5
        p[6, 7] = 4.
        p[7, 6] = 0.
        before = model.steady(self.head, p, self.base)
        after = model.cold(self.head, p, self.base)
        self.assertGreater(after[0], before[0])
        for i in (1, 2, 6, 7):
            self.assertEqual(after[i], before[i])
        for i in range(len(p)):
            self.assertEqual(after[i], model.cold(self.head, p[i:i+1], self.base[i:i+1])[0])
        np.testing.assert_array_equal(after[::-1], model.cold(self.head, p[::-1], self.base[::-1]))
        self.assertTrue(np.all((after >= 0.) & (after <= self.head["max_rul"])))

    def test_scale_and_posterior_bypass(self):
        for head in (dict(self.head, posterior={}), dict(self.head, profiles=[1, 2]),
                     dict(self.head, response38={"use_scale": True})):
            np.testing.assert_array_equal(model.cold(head, self.p, self.base), self.base)


if __name__ == "__main__":
    main()
