"""Per-flight response conflict, saturation and posterior controls."""
import sys
from pathlib import Path
from unittest import TestCase, main

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
import censor_v40 as launch


class Launch(TestCase):
    def setUp(self):
        self.head = dict(response38=dict(edge=-1., width=1., tail=60., noise=.01, slope=5.),
                         typical=75., scatter=10., max_rul=90., profiles=[1, 2, 3, 4], noise=.01)
        p = self.p = np.zeros((8, 20))
        p[:, [1, 2, 3, 4, 6, 7, 8, 9, 13, 14, 15, 16, 19]] = [
            .04, -.8, 9., .85, 1., 2., 1., 0., 72., 51., 76., 54., 68.]
        self.base = np.full(len(p), 72.)

    def test_two_channels_and_hot_alarm(self):
        p = self.p
        p[1, 14] = 90.
        p[2, 16] = 90.
        p[3, 7] = 0.
        p[4, 9] = -1.
        p[5, 4] = .3
        p[6, 6] = 0.
        p[7, 15] = 0.
        before = launch.consensus(self.head, p, self.base, require_sign=True)
        after = launch.cold(self.head, p, self.base)
        self.assertLess(after[0], before[0])
        np.testing.assert_array_equal(after[1:], before[1:])

    def test_neutral_vote_has_no_extrapolation(self):
        p = self.p
        p[:, [2, 7, 8, 9]] = [.2, -1., 0., 0.]
        guarded = launch.consensus(self.head, p, self.base, require_sign=True)
        np.testing.assert_array_equal(guarded, launch.steady(self.head, p, self.base))

    def test_cold_recovery_and_isolation(self):
        p = self.p
        p[:, [2, 7, 8, 15]] = [.2, -1., 0., 85.]
        p[1, 15] = 58.
        p[2, 1] = 0.
        p[3, 8] = 1.
        p[4, 6] = 0.
        self.base[:] = 56.
        before = launch.consensus(self.head, p, self.base, require_sign=True)
        after = launch.cold(self.head, p, self.base)
        self.assertGreater(after[0], before[0])
        np.testing.assert_array_equal(after[1:3], before[1:3])
        for i in range(len(p)):
            self.assertEqual(after[i], launch.cold(self.head, p[i:i+1], self.base[i:i+1])[0])
        alt = dict(self.head, posterior={})
        np.testing.assert_array_equal(launch.cold(alt, p, self.base), self.base)


if __name__ == "__main__":
    main()
