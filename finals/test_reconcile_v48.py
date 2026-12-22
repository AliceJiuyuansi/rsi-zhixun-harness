"""New-device expert disagreement uses only training references and current sensors."""
from copy import deepcopy
from unittest import TestCase, main

# Exercise the archived v49 readouts in this historical test process.
import sys
from pathlib import Path
import test_v13  # establishes the shared source directory
sys.path.insert(0, str(Path(__file__).parent/"variants/lora_ver49/src"))
import test_interval_v47 as fixture
from test_v34 import np
import update_v39 as update


class Reconcile(TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.IntervalClock.setUpClass()
        cls.case = fixture.IntervalClock()

    def prepare(self):
        p, h, _, _ = self.case.prepare()
        r = h["renewal"]
        r.update(weak44=1., regularity=0., heat=0.)
        h["typical"] = r["lifetime"]+2.*r["period"]
        p[:, [1, 32, 17]] = r["trend45"][0]
        p[:, 9] = r["events"]["vote"]
        p[:, 16] = p[:, 15]+r["events"]["lag"]
        return p, h, r

    def test_neutral_and_signed(self):
        p, h, r = self.prepare()
        np.testing.assert_allclose(update.reconcile(h, p, r), 0., atol=1.e-12)
        p[:, 16] += [-40., 0., 40.]
        np.testing.assert_allclose(update.reconcile(h, p, r), [-2., 0., 2.], atol=1.e-12)
        r["regularity"] = .5
        np.testing.assert_allclose(update.reconcile(h, p, r), [-1., 0., 1.], atol=1.e-12)

    def test_short_life_uses_the_paired_difference_without_boost(self):
        p, h, info = self.prepare()
        old = {k: v for k, v in info.items() if k != "progress48"}
        p[:, 32] += [-1., 0., 1.]
        prior, a = update.forecast(h, p, old)
        current, b = update.forecast(h, p, info)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(current-prior, [1., 0., -1.], atol=1.e-9)
        audit = update.compare_readout(h, p, np.zeros(len(p)))
        self.assertEqual(audit["component"], "progress48")
        for k in ("prior_bias", "bias", "durable"):
            self.assertTrue(np.isfinite(audit[k]))

    def test_disabled_and_row_local(self):
        p, h, r = self.prepare()
        p[:, 32] += [-1., 0., 1.]
        before = deepcopy(h)
        verify = update.reconcile(h, p, r)
        self.assertGreater(np.ptp(verify), 1.)
        for i in range(len(p)):
            self.assertAlmostEqual(verify[i], update.reconcile(h, p[i:i+1], r)[0])
        self.assertEqual(before, h)
        for setting in (dict(heat=4.), dict(regularity=1.), dict(weak44=0.), dict(lifetime=h["typical"])):
            np.testing.assert_array_equal(update.reconcile(h, p, dict(r, **setting)), np.zeros(len(p)))


if __name__ == "__main__":
    main()
