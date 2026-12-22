"""A envelope resolution, evidence gate and class-order equivariance."""
import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
import signals


class OrderReadout(unittest.TestCase):
    def test_resolution_and_scale(self):
        phase = np.arange(1024)*2*np.pi/1024
        x = (1.+.2*np.cos(13*phase))*np.cos(211*phase)
        power = signals.modulation(x*x)
        self.assertEqual(power.shape, (32,))
        self.assertEqual(np.argmax(power[16:])+1, 13)
        np.testing.assert_array_equal(signals.modulation(np.stack((x*x, 4*x*x))),
                                      np.stack((power, 16*power)))

    def test_two_conditions_and_label_symmetry(self):
        z = np.zeros((2, 96))
        z[:, -1] = 1.
        logits = np.array([[1., 0., 0., 0.], [.2, 0., 0., 0.]])
        weights = np.zeros((16, 4))
        strong = np.array([0., 4., 0., 0.])
        left = signals.mix_orders(z, logits, weights, strong, 1., 1.)
        np.testing.assert_array_equal(left[0], logits[0])
        self.assertEqual(left[1].argmax(), 1)
        low = signals.mix_orders(z, logits, weights, strong/4., 1., 1.)
        np.testing.assert_array_equal(low, logits)
        order = [2, 0, 3, 1]
        right = signals.mix_orders(z, logits[:, order], weights[:, order], strong[order], 1., 1.)
        np.testing.assert_allclose(right, left[:, order], atol=1.e-12, rtol=0.)


if __name__ == "__main__":
    unittest.main()
