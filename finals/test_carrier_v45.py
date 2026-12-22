"""Carrier moments apply only to the v45 A head and uncertain fault votes."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
import signals


class CarrierTests(unittest.TestCase):
    def test_carrier_and_guards(self):
        x = np.zeros((6, 96))
        x[:, :64] = -50.
        x[:, [32, 44]] = 0.
        x[:, 64:80] = np.log(12.)
        # A narrower, lower carrier and inner-order peak.
        x[1, [32, 44]] = -50.
        x[1, [28, 34]] = 0.
        x[1, 80+13] = np.log(9.)
        x[1, 64:80] = np.log(19.)
        logits = np.eye(4)[[2, 2, 0, 1, 1, 2]]*.4
        logits[3] *= 3.
        x[4, 64:80] = np.log(30.)
        old = logits.copy()

        def solve(features, scores, race, enabled=True):
            return signals.mix_orders(features, scores, np.zeros((16, 4)),
                                      np.zeros(4), 1., 1., race, enabled)

        race = [1, 2, 3]
        result = solve(x, logits, race)
        np.testing.assert_array_equal(solve(x, logits, race, None).argmax(1), old.argmax(1))
        np.testing.assert_array_equal(logits, old)
        np.testing.assert_array_equal(result.argmax(1), [3, 1, 0, 1, 1, 3])
        perm = [3, 2, 0, 1]
        shifted = solve(x, logits[:, perm], [perm.index(i) for i in race])
        np.testing.assert_allclose(shifted, result[:, perm], rtol=0, atol=1.e-12)
        gain = x.copy()
        gain[:, :64] += 13.
        gain[:, 64:] += 26.
        np.testing.assert_allclose(solve(gain, logits, race), result, rtol=0, atol=1.e-12)
        single = np.vstack([solve(f[None], y[None], race) for f, y in zip(x, logits)])
        np.testing.assert_allclose(single, result, rtol=0, atol=1.e-12)


if __name__ == "__main__":
    unittest.main()
