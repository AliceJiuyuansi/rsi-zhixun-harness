"""Bounded launch pooling and the transient compatibility path."""
from unittest import TestCase, main

import test_v38 as fixture
from test_v34 import state, np
import censor_v40 as launch


class LaunchReserve(TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Controller38.setUpClass()
        cls.model = fixture.Controller38.clock

    def test_same_flight_without_history(self):
        h = self.model.meta["signal_v5"]
        p = state.project(self.model, fixture.Controller38.train["x"][:15])
        ref = state.predict({k: v for k, v in h.items() if k != "response38"}, p[:, :19])
        prev = launch.transient43(h, p, ref)
        now = launch.cold(h, p, ref)
        np.testing.assert_array_equal(launch.cold(dict(h, launch_complete=True), p, ref), prev)
        np.testing.assert_allclose(now, state.predict(h, p))
        self.assertTrue(np.any(abs(now-prev) > .01))
        self.assertTrue((abs(now-prev) <= np.maximum(.6, .45*p[:, 3])+1.e-8).all())
        np.testing.assert_allclose(now[::-1], [state.predict(h, row[None])[0] for row in p[::-1]])

    def test_handoff(self):
        h = self.model.meta["signal_v5"]
        p = state.project(self.model, fixture.Controller38.train["x"][:4])
        p[:2, 4], p[2:, 6] = .5, 0.
        b = np.full(4, 70.)
        np.testing.assert_array_equal(launch.cold(h, p, b), launch.transient43(h, p, b))
        np.testing.assert_array_equal(launch.cold(dict(h, posterior={}), p, b), b)


if __name__ == "__main__":
    main()
