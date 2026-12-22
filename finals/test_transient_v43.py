"""Thermal displacement, single-flight ordering and legacy checks."""
from copy import deepcopy
from unittest import TestCase, main

import test_v38 as fixture
from test_v34 import state, np
import censor_v40 as launch


class Transient(TestCase):
    def test_projection_and_compatibility(self):
        fixture.Controller38.setUpClass()
        model = fixture.Controller38.clock
        x = fixture.Controller38.train["x"][:8]
        p = state.project(model, x)
        self.assertEqual(p.shape, (8, 35))
        np.testing.assert_allclose(p[::-1], [state.project(model, a[None])[0]
                                            for a in x[::-1]], atol=1.e-8)
        older = deepcopy(model)
        older.meta["signal_v5"]["response38"].pop("flight43")
        prior = state.project(older, x)
        self.assertEqual(prior.shape, (8, 32))
        np.testing.assert_allclose(p[:, :32], prior, atol=1.e-8)

    def test_disagreement_requires_directional_support(self):
        h = dict(response38=dict(flight43={}, edge=-1., width=1., tail=60., noise=.01,
                                 slope=5.), noise=.01, profiles=[1, 2, 3],
                 typical=75., max_rul=92., scatter=10.)
        p = np.zeros((8, 35))
        p[:, [1, 3, 4, 6, 7, 9, 13, 19]] = [.03, 10., .9, 1., 1., 0., 70., 70.]
        base = np.full(len(p), 70.)
        p[:, 32:] = [[0., 0., 90.], [0., 0., 30.], [6., 0., 90.], [6., 0., 30.],
                     [3., 0., 90.], [3., 3., 90.], [3., 0., 30.], [0., 0., 90.]]
        p[-1, 6] = 0.
        ref = launch.consensus(h, p, base)
        actual = launch.cold(h, p, base)
        self.assertGreater(actual[0], ref[0])
        self.assertLess(actual[3], ref[3])
        self.assertLess(actual[5], ref[5])
        unchanged = [1, 2, 4, 6, 7]
        np.testing.assert_array_equal(actual[unchanged], ref[unchanged])
        self.assertTrue((abs(actual-ref) <= p[:, 3]).all())
        np.testing.assert_array_equal(launch.cold(dict(h, posterior={}), p, base), base)


if __name__ == "__main__":
    main()
