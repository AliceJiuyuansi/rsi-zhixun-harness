"""Independent RUL and deployment safety properties on synthetic trajectories."""
from pathlib import Path
import sys
from unittest import TestCase, main

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
import cold_v36 as head
from evidence import TrainingSplit


class Absolute(TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(1236594)
        y = np.tile(np.arange(72., 0., -1.), 3)
        cls.groups = np.split(np.arange(len(y)), 3)
        x = rng.normal(size=(len(y), 257))
        x[:, 73] = (72.-y)/360. + .001*rng.normal(size=len(y))
        x[:, -1] = 1.
        cls.train = TrainingSplit(x=x, y=y)
        cls.h = dict(condition=np.zeros((55, 12)), mean=np.zeros(12),
                     axis=np.eye(12)[0], origin=0., typical=72., kappa=5.,
                     max_rul=90., profiles=[1, 2, 3], noise=.02, scatter=7.)
        cls.h["independent"] = head.fit(cls.h, cls.train, cls.groups)
        cls.x = x[:8]
        p = cls.p = np.zeros((8, 18))
        p[:, 3:10] = [7., .9, 62., 1., 0., 0., -.4]
        p[:, 14:17] = [60., 61., 62.]

    def test_provenance(self):
        with self.assertRaises(ValueError):
            head.fit(self.h, dict(self.train), self.groups)
        with self.assertRaises(ValueError):
            head.fit(self.h, TrainingSplit(self.train, projected=True), self.groups)

    def test_absolute_does_not_read_prior_lifetime(self):
        alt = self.p.copy()
        alt[:, [0, 5, 10, 13]] = 1.e6
        out = head.project(self.h, self.x, self.p)
        self.assertEqual(out.shape, (8, 3))
        self.assertTrue(np.all(np.isfinite(out)))
        self.assertTrue(np.all((out[:, 0] >= 0.) & (out[:, 0] <= self.h["max_rul"])))
        np.testing.assert_array_equal(out, head.project(self.h, self.x, alt))
        rows = [head.project(self.h, x[None], p[None]) for x, p in zip(self.x, self.p)]
        np.testing.assert_allclose(out, np.vstack(rows), rtol=0., atol=1.e-8)

    def test_unsupported(self):
        p = self.p.copy()
        p[0, 6] = 0.
        p[1:3, 8] = 1.
        p[2, 7], p[2, 9] = 8., .1
        out = head.project(self.h, self.x, p)
        self.assertEqual(out[0, 0], p[0, 5])
        np.testing.assert_array_equal(out[:3, 1], 0.)
        self.assertGreater(out[3:, 1].min(), 0.)
        few = head.project(dict(self.h, profiles=[1, 2]), self.x, p)
        np.testing.assert_array_equal(few[:, 1], 0.)

    def test_bounded_deployment_and_posterior_precedence(self):
        base = self.p[:, 5]
        p = np.column_stack((self.p, np.tile([85., .65, 0.], (8, 1))))
        out = head.cold(self.h, p, base)
        np.testing.assert_allclose(out, base+2.6)
        for h in ({}, dict(self.h, posterior={})):
            np.testing.assert_array_equal(base, head.cold(h, p, base))


if __name__ == "__main__":
    main()
