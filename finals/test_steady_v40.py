"""Independent C launch checks for the v40 release."""
from pathlib import Path
import sys
from unittest import TestCase, main

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
import censor_v40 as model


class ColdEvidence(TestCase):
    def setUp(self):
        self.h = dict(response38=dict(edge=-1., width=1., tail=60., noise=.01, slope=5.),
                      typical=75., scatter=10., max_rul=90., profiles=[1, 2, 3], noise=.01)
        p = np.zeros((6, 20))
        p[:, [1, 3, 4, 6, 7, 8, 9, 13, 14, 16, 19]] = [.08, 8., .9, 1., 0., 0., 1., 60., 50., 70., 72.]
        p[1, 13] = 64.5
        p[2, 6] = 0.
        p[3, 8] = 1.
        p[4, 9] = -.2
        p[5, 9] = -1.
        self.p = p
        self.base = np.full(len(p), 65.)

    def test_supported_direction(self):
        out = model.cold(self.h, self.p, self.base)
        self.assertGreater(out[0], 65.)
        self.assertLess(out[1], 65.)
        self.assertEqual(out[2], self.base[2])
        self.assertEqual(out[3], self.base[3])
        self.assertGreater(out[5], self.base[5])
        for i in reversed(range(len(out))):
            self.assertEqual(out[i], model.cold(self.h, self.p[i:i+1], self.base[i:i+1])[0])

    def test_non_launch_branches(self):
        for h in (dict(self.h, posterior={}), dict(self.h, profiles=[1, 2]),
                  dict(self.h, response38={"use_scale": True})):
            np.testing.assert_array_equal(model.cold(h, self.p, self.base), self.base)

    def test_strong_unknown_only(self):
        self.p[:, 8] = 1.
        self.p[:, 14] = 85.
        self.p[:, 16] = 71.
        self.p[:, 9] = [1., .6, 0., -.1, -.9, -1.]
        out = model.cold(self.h, self.p, self.base)
        old = model.previous(self.h, self.p, self.base)
        self.assertGreater(out[0], old[0])
        np.testing.assert_array_equal(out[1:], old[1:])


if __name__ == "__main__":
    main()
