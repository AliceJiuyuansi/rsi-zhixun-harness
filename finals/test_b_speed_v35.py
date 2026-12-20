"""Check exact branches of the IMS tail correction on legal v4 waveforms."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
from baselines.data import decode_signal
import ims
from test_v30_b import row


class TailCost(unittest.TestCase):
    def setUp(self):
        self.inputs = json.loads(row(35))["inputs"]
        signal = decode_signal(self.inputs)
        signal -= signal.sum()/len(signal)
        rms = np.sqrt(np.einsum("i,i->", signal, signal)/len(signal))
        self.inputs.update(rms_recent=round(float(rms), 9), rms_relative=1.)
        signal /= rms
        self.crest = round(float(np.abs(signal).max()), 9)
        square = np.square(signal)
        self.kurt = round(float(np.einsum("i,i->", square, square))/len(signal), 9)
        self.head = dict(anchor="reference", mean=[0.]*128, scale=[1.]*128,
                         weights=[0.]*128, max_rul=100., tail=50., bias=80.,
                         spec={"cap": .45}, threshold=(1., self.kurt, self.crest))
        self.model = SimpleNamespace(meta={"paths": ims._SCHEMA, "signal_v5": self.head})

    def test_piecewise_exactness(self):
        for raw in (-1., 0., 49., 50., 51., 100., 105.):
            self.head["bias"] = raw
            initial = min(100., max(0., raw))
            for k, c in ((1., 1.), (.9, 1.), (1., .9), (.4, 1.)):
                for a in (2., 1., .93, np.nextafter(.75, 1.), .75,
                          np.nextafter(.75, 0.), .3):
                    _, b, d = self.head["threshold"] = (a, self.kurt*k, self.crest*c)
                    severity = max(1./a, self.kurt/b, self.crest/d)
                    factor = .45*min(1., max(0., (severity-1)*3))
                    expected = initial + factor*min(0., 50.-initial)
                    self.assertEqual(ims.predict(self.model, self.inputs), expected)

    def test_short_circuit(self):
        with patch.object(ims.np, "square", side_effect=AssertionError("unneeded kurtosis")):
            self.head["bias"] = 50.
            self.assertEqual(ims.predict(self.model, self.inputs), 50.)
            self.head.update(bias=80., threshold=(.5, self.kurt, self.crest))
            self.assertEqual(ims.predict(self.model, self.inputs), 66.5)

    def test_still_checks_inputs(self):
        self.head["bias"] = 0.
        for field, value in (("rms_recent", False), ("rms_relative", float("nan")),
                             ("ims_i16le_planes", "!")):
            with self.assertRaises(ValueError):
                ims.predict(self.model, {**self.inputs, field: value})


if __name__ == "__main__":
    unittest.main()
