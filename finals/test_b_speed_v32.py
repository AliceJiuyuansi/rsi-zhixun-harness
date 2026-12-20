"""Check exact IMS feature bytes under scratch reuse and short final tiles."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
from baselines.data import signal_features
import ims_v30
import signals


class IMSScratch(unittest.TestCase):
    def test_reused_tile(self):
        rng = np.random.default_rng(3200)
        shape = (ims_v30._TILE, 20480)
        scratch = np.full(shape, np.nan)
        for size in (shape[0], 1, shape[0]-1, 2, shape[0]):
            wave = rng.integers(-32768, 32768, size=(size, shape[1]), dtype=np.int16)
            wave[0] = 32767
            wave[0, -1] = 32766
            if size > 1:
                wave[1, ::2], wave[1, 1::2] = -32768, 32767
            wave = wave/1000.0
            summaries = rng.random((size, 2))
            out = np.full((size, 136), np.nan)
            out[:, 6:8] = summaries
            expected = []
            for row, (recent, relative) in zip(wave, summaries):
                inputs = dict(ims_i16le_planes="", rms_recent=recent, rms_relative=relative)
                values = signal_features(inputs, row)
                expected.append([values[k] for k in sorted(values)]+list(signals.features(row, None)))
            ims_v30.features(wave, out, scratch[:size])
            reference = np.asarray(expected, dtype=np.float64)
            np.testing.assert_array_equal(out.view(np.uint64), reference.view(np.uint64))

    def test_constant_still_rejected(self):
        wave = np.zeros((2, 20480))
        wave[0, 3] = 1
        with self.assertRaisesRegex(ValueError, "constant vibration"):
            ims_v30.features(wave, np.empty((2, 136)), np.empty_like(wave))


if __name__ == "__main__":
    unittest.main()
