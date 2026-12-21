"""A temporary first-release forecast must not commit a rejected clock."""
from copy import deepcopy
from unittest import TestCase, main
from unittest.mock import patch

import test_v38 as fixture
from test_v38 import TrainingSplit, state, drift, np
import update_v39 as event


class Overlay(TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Controller38.setUpClass()
        cls.clock = fixture.Controller38.clock
        cls.points = state.project(cls.clock, fixture.Controller38.train["x"][:8])
        cls.stats = dict(rmse=3., fresh_rmse=1., historic_rmse=3., worst_loss=4.)

    def release(self, n=4):
        return TrainingSplit(x=self.points[:n].copy(), y=np.linspace(62., 62.-2.*(n-1), n),
                             keys=[bytes([i]) for i in range(n)], projected=True,
                             sha256=f"release{n}", new=np.ones(n, dtype=bool))

    def veto(self, t, loss):
        seed = deepcopy(self.clock)
        snapshot = deepcopy(seed.meta)
        candidate = state.fit(seed, t, event.SPECS["A15"])

        def reject(*_):
            return self.stats, dict(passed=False, validation=False, reason="transfer")

        with patch("drift.measure", return_value=dict(self.stats, worst_loss=loss)):
            _, verdict = event.review(seed, candidate, t, self.stats, {"x": self.points}, reject)
        self.assertEqual(snapshot, seed.meta)
        return candidate, verdict

    def test_temporary_only(self):
        child, verdict = self.veto(self.release(), 4.)
        h = child.meta["signal_v5"]
        self.assertTrue(verdict["rate"]["active"])
        self.assertTrue(verdict["rate"]["overlay"])
        self.assertNotIn("posterior", h)
        self.assertEqual(h["consumed"], self.clock.meta["signal_v5"]["consumed"])
        self.assertEqual(h["train"], "release4")
        self.assertEqual(drift.menu(child.meta, h["train"], self.stats, [], 1, 4, control=38)[0],
                         {"A8": None})
        bare = state.durable(child)
        self.assertNotIn("renewal", bare.meta["signal_v5"])
        prior = state.predict(self.clock.meta["signal_v5"], self.points)
        np.testing.assert_allclose(state.predict(h, self.points), event.predict(h, self.points, prior))
        # Pending training labels remain available. Compare with a fresh
        # parent on the same accumulated release, including permanent state.
        successor = state.fit(child, self.release(8), event.SPECS["A15"])
        direct = state.fit(self.clock, self.release(8), event.SPECS["A15"])
        self.assertEqual(successor.meta, direct.meta)

    def test_no_permanent_override(self):
        for n, loss in ((4, 30.), (8, 4.)):
            child, verdict = self.veto(self.release(n), loss)
            self.assertFalse(verdict["passed"])
            self.assertFalse(verdict["rate"]["active"])


if __name__ == "__main__":
    main()
