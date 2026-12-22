"""One-flight correction guard, routing consistency and signal isolation."""
import sys
from pathlib import Path
from unittest import TestCase, main

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
from censor_v40 import restore, sensor_model


class Sensor(TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(43)
        cls.x = np.zeros((80, 257))
        cls.x[:, -1] = 1.
        cls.x[:, 73:85] = 1.+rng.normal(0., 1.e-5, (80, 12))
        cls.head = dict(condition=np.zeros((55, 12)), mean=np.ones(12))
        test = sensor_model(cls.head, cls.x)
        cls.head["response38"] = dict(sensor43=test)

    def test_source_and_thermal_mode(self):
        self.assertIs(restore(self.head, self.x), self.x)
        thermal = self.x.copy()
        thermal[:, 77] += .02
        self.assertIs(restore(self.head, thermal), thermal)
        self.assertIs(restore({}, thermal), thermal)

    def test_rejection_and_single_channel(self):
        x = self.x[:4].copy()
        for start in (73, 140, 207, 219, 231, 243):
            x[:3, start] += .01
        x[1, 81] += .01
        x[2, -1] = 0.
        orig = x.copy()
        clean = restore(self.head, x)
        np.testing.assert_array_equal(orig, x)
        np.testing.assert_array_equal(clean[1:], x[1:])
        for start in (73, 140, 207, 219, 231, 243):
            self.assertLess(abs(clean[0, start]-self.x[0, start]), .0001)
        for j in range(len(x)):
            np.testing.assert_allclose(clean[j], restore(self.head, x[j:j+1])[0], atol=1.e-12)


if __name__ == "__main__":
    main()
