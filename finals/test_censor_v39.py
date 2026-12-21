"""Cold readout selection, projection reuse and extrapolation limits."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
import censor_v39 as model
import signals


class CensoredAge(TestCase):
    def setUp(self):
        self.h = dict(response38=dict(edge=-1., width=1., tail=60., noise=.01, slope=5.),
                      typical=75., max_rul=90., profiles=[1, 2, 3], noise=.01)
        self.p = np.zeros((6, 20))
        self.p[:, [1, 3, 4, 6, 7, 8, 9, 19]] = [-.01, 8., .93, 1., -4., 1., .1, 83.]
        self.p[1, 6] = 0.
        self.p[2, 7] = 0.
        self.p[3, 8] = 0.
        self.p[4, 1] = .12
        self.p[5, [1, 4, 9, 14, 16]] = [.08, .68, 1., 65., 67.]
        self.base = np.array([72., 70., 70., 70., 70., 40.])

    def test_disagreement_is_bounded_and_pointwise(self):
        out = model.cold(self.h, self.p, self.base)
        self.assertEqual(out[0], 64.)
        np.testing.assert_array_equal(out[1:5], self.base[1:5])
        self.assertEqual(out[5], 56.)
        for i in reversed(range(len(out))):
            self.assertEqual(out[i], model.cold(self.h, self.p[i:i+1], self.base[i:i+1])[0])
        for h in [dict(self.h, posterior={}), dict(self.h, profiles=[1, 2])]:
            np.testing.assert_array_equal(model.cold(h, self.p, self.base), self.base)

    def test_only_the_same_fitted_head_can_be_reused(self):
        child = SimpleNamespace(meta=dict(signal_v5=self.h))
        before = dict(rmse=5., worst_loss=6.)
        veto = dict(rmse=4., worst_loss=7.)
        ok = dict(rmse=4., worst_loss=5.)
        val = dict(x=self.p.copy(), projected=True)
        for a, b, readout in [(ok, veto, "clock"), (veto, veto, "rejected"), (veto, ok, "scale")]:
            with patch.object(signals, "measure", side_effect=[a, b]) as check:
                out = model.select(child, val, before)
                self.assertEqual(check.call_count, 1 if a == ok else 2)
                self.assertEqual(out, b if a == veto else a)
                self.assertEqual(self.h["launch_selection"]["readout"], readout)
                self.assertEqual(bool(self.h["response38"].get("use_scale")), readout == "scale")
        np.testing.assert_array_equal(model.cold(self.h, self.p, self.base), self.base)
        np.testing.assert_array_equal(self.p, val["x"])
        with self.assertRaises(ValueError):
            model.select(child, {}, before)


if __name__ == "__main__":
    main()
