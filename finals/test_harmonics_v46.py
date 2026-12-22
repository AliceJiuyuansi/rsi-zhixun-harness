"""Only corroborated inner-race evidence may override confident predictions."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
import signals


class HarmonicsTests(unittest.TestCase):
    def test_witness(self):
        x = np.full((6, 96), -10.)
        x[:, [64+3, 64+6, 64+10]] = np.log(10.)
        x[:, 80+13] = 0.
        # Two controls: an isolated inner peak and an outer-race order.
        x[4, 64:80] = 0.
        x[5, 80+8] = 1.
        logits = np.eye(4)[[0, 2, 2, 0, 0, 0]]
        physical = np.eye(4)[[1, 1, 2, 1, 1, 1]]
        strength = np.array([2., 2., 2., 1.5, 2., 2.])

        def solve(rows, enabled=True, gain=0.):
            z = x[rows].copy()
            z[:, :64] += gain
            z[:, 64:] += 2.*gain
            score = logits[rows]
            return signals._race_contrast(
                z, score, score.copy(), np.ones(len(z)), physical[rows], strength[rows],
                1., [1, 2, 3], True, enabled)

        all_rows = np.arange(len(x))
        mixed = solve(all_rows)
        np.testing.assert_array_equal(mixed.argmax(1), [1, 1, 2, 0, 0, 0])
        np.testing.assert_array_equal(solve(all_rows, False), logits)
        np.testing.assert_allclose(solve(all_rows, gain=6.), mixed, rtol=0, atol=1.e-12)
        single = np.vstack([solve([i]) for i in all_rows])
        np.testing.assert_allclose(single, mixed, rtol=0, atol=1.e-12)

    def test_confident_order_path(self):
        x = np.full((1, 96), -10.)
        x[:, [64+3, 64+6, 64+10]] = np.log(10.)
        x[:, 80+13] = 0.
        logits = np.eye(4)[[0]]
        args = (x, logits, np.zeros((16, 4)), np.array([0., 2., 0., 0.]),
                1., 1., [1, 2, 3], True)
        np.testing.assert_array_equal(signals.mix_orders(*args), logits)
        self.assertEqual(signals.mix_orders(*args, True).argmax(), 1)


if __name__ == "__main__":
    unittest.main()
