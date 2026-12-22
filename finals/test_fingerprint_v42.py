"""Only early training flights define the C device signature covariance."""
from copy import deepcopy
import json
from unittest import TestCase, main

import test_v38 as fixture
from test_v34 import TrainingSplit, state, np
import update_v39 as update


class Fingerprint(TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Controller38.setUpClass()
        cls.model = fixture.Controller38.clock
        cls.train = fixture.Controller38.train

    def test_fixed_signature_and_reordering(self):
        head = self.model.meta["signal_v5"]
        x = self.train["x"][:8]
        rows = state.project(self.model, x)
        self.assertEqual(rows.shape[1], state.projection_width(head))
        batch = [state.project(self.model, row[None])[0, 20:32] for row in x[::-1]]
        np.testing.assert_allclose(batch, rows[::-1, 20:32], atol=1.e-8)
        legacy = deepcopy(self.model)
        legacy.meta["signal_v5"].pop("fingerprint")
        old = state.project(legacy, x)
        self.assertEqual(old.shape, (8, 20))
        np.testing.assert_allclose(rows[:, :20], old, atol=1.e-8)

    def test_different_route_discounts_transfer(self):
        x = state.project(self.model, self.train["x"][:4])
        x[:, 8] = 1.
        x[:, [1, 2, 7, 9]] = [.01, 1., 0., 0.]
        x[:, 6] = 1.
        t = TrainingSplit(x=x, y=np.array([75., 71., 69., 68.]), projected=True,
                          sha256="flight", new=np.ones(4, dtype=bool))
        h = state.fit(self.model, t, update.SPECS["A15"]).meta["signal_v5"]
        info = json.loads(json.dumps(h["renewal"], allow_nan=False))
        # Force a different cold readout and check the learned phase is
        # unaffected on an ordinary route where the offset has full weight.
        from unittest.mock import patch
        x[:, 8] = 0.
        def phase():
            return state.fit(self.model, t, update.SPECS["A15"]).meta["signal_v5"]["renewal"]["phase_shift"]
        reference = phase()
        with patch("censor_v40.cold", side_effect=lambda h, p, base: 0.*base):
            self.assertEqual(reference, phase())
        x[:, 8] = 1.
        np.testing.assert_allclose(info["origin42"], x[:, 20:32].mean(0))
        p = np.repeat(x[:1], 3, axis=0)
        p[:, 4] = .8
        p[:, 20:32] = info["origin42"]
        p[1, 20:32] += 10.
        p[2, 6] = 0.
        target, w = update.forecast(h, p, info)
        self.assertEqual(target[0], target[1])
        self.assertGreater(w[0], w[1])
        self.assertEqual(w[2], 0.)
        np.testing.assert_allclose(w, update.forecast(h, p[::-1], info)[1][::-1])


if __name__ == "__main__":
    main()
