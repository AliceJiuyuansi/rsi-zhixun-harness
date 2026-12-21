"""Properties of the C directional response estimator on synthetic engines."""
import json
from pathlib import Path
import sys
from unittest import TestCase, main

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import cold_v35
from evidence import TrainingSplit
import response_v38 as head


class DirectionalClock(TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(3809)
        y = np.tile(np.arange(71., -1., -1.), 3)
        groups = np.split(np.arange(len(y)), 3)
        x = rng.normal(size=(len(y), 257))
        x[:, 73] = (71.-y)/450. + .005*(x[:, 140]-x[:, 207])
        x[:, -1] = 1.
        h = dict(condition=np.zeros((55, 12)), mean=np.zeros(12), noise=.006,
                 axis=np.eye(12)[0], origin=0., typical=71., max_rul=92.,
                 profiles=[1, 2, 3], scatter=8.)
        train = TrainingSplit(x=x, y=y)
        h["scale"] = cold_v35.fit(h, train, groups)
        state = head.fit(h, train, groups)
        h["response38"] = json.loads(json.dumps(state, allow_nan=False))
        cls.h, cls.train, cls.groups, cls.x = h, train, groups, x[:8]
        p = cls.p = np.zeros((8, 19))
        p[:, [1, 4, 5, 6, 9, 15, 16]] = [.01, .90, 48., 1., -.9, 68., 63.]
        p[0, 7] = 6.
        p[1, 9] = 1.

    def test_fit_only_sources(self):
        with self.assertRaises(ValueError):
            head.fit(self.h, dict(self.train), self.groups)
        for train in (TrainingSplit(self.train, projected=True),
                      TrainingSplit(self.train, x=self.train["x"][:, :-1])):
            with self.assertRaises(ValueError):
                head.fit(self.h, train, self.groups)

    def test_absolute_and_pointwise(self):
        estimate = head.project(self.h, self.x, self.p)
        self.assertEqual(estimate.shape, (8, 1))
        self.assertTrue(np.all((0. <= estimate) & (estimate <= self.h["max_rul"])))
        alt = self.p.copy()
        alt[:, [0, 5, 10, 13]] = 999.
        for i in range(len(alt)):
            one = head.project(self.h, self.x[i:i+1], alt[i:i+1])
            np.testing.assert_allclose(estimate[i:i+1], one, rtol=0., atol=1.e-8)
        swapped = self.x.copy()
        swapped[:, 85:152], swapped[:, 152:219] = self.x[:, 152:219], self.x[:, 85:152]
        self.assertGreater(np.max(abs(head.project(self.h, swapped, self.p)-estimate)), .01)

    def test_bypass_and_bounds(self):
        base = np.full(len(self.p), 65.)
        p = np.column_stack((self.p, np.full(len(self.p), 90.)))
        p[2, 6] = 0.
        p[3, 8] = 1.
        p[4, 4] = .45
        p[5, 19] = 65.01
        p[6, 1] = .20
        p[7, 4] = .65
        result = head.cold(self.h, p, base)
        self.assertTrue(np.all(result[:2] > base[:2]))
        self.assertLessEqual(np.max(abs(result-base)), 6.4+1.e-10)
        np.testing.assert_array_equal(result[2:], base[2:])
        for h in ({}, dict(self.h, profiles=[1, 2]), dict(self.h, posterior={})):
            np.testing.assert_array_equal(head.cold(h, p, base), base)


if __name__ == "__main__":
    main()
