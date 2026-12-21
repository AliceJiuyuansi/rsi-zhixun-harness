"""Sensor conditioning is release-local, row-local and reversible."""
from copy import deepcopy
import json
from unittest import TestCase, main

import test_renew_v36 as fixture
from test_v30 import np, state
import update_v39 as update


class FirstRelease(TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Arrival.setUpClass()
        cls.case = fixture.Arrival()
        cls.spec = update.SPECS["A15"]

    def head(self, vote, heat=0., regular=False):
        t = self.case.release()
        t["y"] = np.array([72., 71., 70., 69.] if regular else [72., 68., 66., 61.])
        t["x"][:, 9] = vote
        t["x"][:, 7] = heat
        return state.fit(self.case.model, t, self.spec).meta["signal_v5"]

    def test_lifetime_conditions_only_sparse_first_label(self):
        fast = self.head(-1.)["renewal"]
        slow = self.head(1.)["renewal"]
        self.assertAlmostEqual(slow["lifetime"]-fast["lifetime"],
                               .5*(slow["period"]-1.)*(1.-slow["regularity"]))
        self.assertGreater(slow["lifetime"], fast["lifetime"])
        for vote in [-1., 1.]:
            self.assertAlmostEqual(self.head(vote, regular=True)["renewal"]["lifetime"], 73.)

    def test_adjacency_does_not_force_a_dense_posterior(self):
        h = self.head(-1., regular=True)
        h["max_rul"] = 90.
        info = h["renewal"]
        p = self.case.p[:2].copy()
        p[:, 17] = 0.
        p[:, 9] = -1.
        p[:, 1] = np.array([info["mean"][2], info["mean"][8]])*h["noise"]
        self.assertTrue(info["events"]["sparse"])
        full = update.forecast(h, p, info)[0]
        dense = deepcopy(info)
        dense["events"].pop("sparse")
        ref = update.forecast(h, p, dense)[0]
        self.assertAlmostEqual(full[0], ref[0])
        self.assertLess(full[1], ref[1])

    def test_novel_device_radius_and_disagreement(self):
        t = self.case.release()
        t["y"] = np.array([72., 68., 66., 61.])
        t["x"][:, 8:10] = [1., -1.]
        h = state.fit(self.case.model, t, self.spec).meta["signal_v5"]
        h["max_rul"] = 100.
        info = h["renewal"]
        self.assertAlmostEqual(info["events"]["transport"], 1.)
        x = np.repeat(t["x"][:1], 3, axis=0)
        x[:, 1] += 2.*h["noise"]
        x[:, 17] = 0.
        x[1, 9] = 1.
        x[2, 6] = 0.
        base = np.full(3, 95.)
        out = update.predict(h, x, base)
        self.assertAlmostEqual(base[0]-out[0], .30*info["lifetime"])
        self.assertGreater(out[1], out[0])
        self.assertEqual(out[2], base[2])
        copy = json.loads(json.dumps(h))
        single = [update.predict(copy, row[None], base[:1])[0] for row in x[::-1]]
        np.testing.assert_allclose(out, single[::-1], atol=1.e-9, rtol=0.)

    def test_exposure_and_batch_invariance(self):
        parent = deepcopy(self.case.model.meta)
        h = self.head(1., 4.)
        h["max_rul"] = 90.
        info = h["renewal"]
        self.assertAlmostEqual(info["events"]["pressure"], .35)
        self.assertAlmostEqual(self.head(1.)["renewal"]["events"]["pressure"], .2)
        self.assertTrue(info["events"]["conditional"])
        p = self.case.p.copy()
        p[:, 1] = info["mean"][2]*h["noise"]
        p[:, 7] = 4.
        p[:, 9] = np.linspace(.7, 1., len(p))
        p[:, 17] = np.linspace(-1., 1., len(p))
        p[:, 8] = np.linspace(.5, 0., len(p))
        p[-1, 6] = 0.
        before = deepcopy(info)
        target, support = update.forecast(h, p, info)
        restored = json.loads(json.dumps(info, allow_nan=False))
        single = [update.forecast(h, row[None], restored)[0][0] for row in p[::-1]]
        np.testing.assert_allclose(target, single[::-1], rtol=0., atol=1.e-10)
        self.assertEqual(support[-1], 0.)
        self.assertTrue(np.isfinite(target).all())
        restored["events"].pop("conditional")
        old = update.forecast(h, p, restored)[0]
        self.assertTrue(np.any(np.abs(old-target) > 1.e-5))
        self.assertEqual(info, before)
        self.assertEqual(self.case.model.meta, parent)


if __name__ == "__main__":
    main()
