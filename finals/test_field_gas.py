"""Offline C regressions against each candidate's actual package mapping."""
from contextlib import contextmanager
from copy import deepcopy
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent
PACKAGES = json.loads((ROOT / 'packages.json').read_text())
VARIANTS = ('lab60_risk', 'lab60_gas', 'lab60_brisk', 'lab60_bgas')


@contextmanager
def candidate(name):
    def load(module):
        path = PACKAGES[name]['src/' + module.replace('.', '/') + '.py']
        spec = spec_from_file_location(module, ROOT / path)
        assert spec is not None and spec.loader is not None
        obj = module_from_spec(spec)
        sys.modules[module] = obj
        spec.loader.exec_module(obj)
        return obj

    with patch.dict(sys.modules), patch.object(sys, 'path', [str(ROOT / 'src'), *sys.path]):
        load('signals')
        gas = load('c_inverse') if 'src/c_inverse.py' in PACKAGES[name] else None
        yield gas, load('drift'), load('baselines.model').Model


def flights(n):
    ref = [20000, .6, 70, 460, 520, 760, 1100, 900, 1, 8, 1, 15, 1, 40, 20, 2100, 8000, 3]
    return np.random.default_rng(60).uniform(.95, 1.05, (n, 512, 18)) * ref


class FieldGasTest(unittest.TestCase):
    def test_unused_zero_channels_preserve_features_and_stats(self):
        for name in VARIANTS:
            with self.subTest(name=name), candidate(name) as (gas, _, _):
                x = flights(1)[0]
                before, after = {}, {}
                expected = gas.features(x, before)
                self.assertTrue(expected[28:].any())
                x[:, [8, 10, 12]] = 0
                np.testing.assert_array_equal(gas.features(x, after), expected)
                for key in before:
                    np.testing.assert_array_equal(after[key], before[key])

    def test_nonpositive_gas_keeps_thermal_moments(self):
        for name in VARIANTS:
            with self.subTest(name=name), candidate(name) as (gas, _, _), np.errstate(all='raise'):
                x = flights(1)[0]
                before, after = {}, {}
                expected = gas.features(x, before)
                x[17, 9] = 0
                actual = gas.features(x, after)
                np.testing.assert_array_equal(actual[:28], expected[:28])
                for key in ('gram', 'rhs'):
                    np.testing.assert_array_equal(after[key], before[key])
                for col in (3, 4, 5, 6, 7, 9, 11, 13, 14, 15, 16, 17):
                    bad = flights(1)[0]
                    for value in (0, -1):
                        bad[127, col] = value
                        row = gas.features(bad, None)
                        self.assertTrue(np.isfinite(row).all())
                        np.testing.assert_array_equal(row[28:], np.zeros(35))

    def test_a7_training_and_row_fallback(self):
        for name in VARIANTS:
            with self.subTest(name=name), candidate(name) as (gas, drift, Model):
                samples = flights(24)
                y = np.arange(len(samples)) * 3. + 1.

                def training():
                    stats = {}
                    x = np.vstack([np.r_[s.mean(0), gas.features(s, stats)] for s in samples])
                    return drift.TrainingSplit(x=x, y=y, condition=stats, sha256='unit')

                train = training()
                parent = Model('regression', list(map(str, range(18))), [], train['x'][:, :18], y)
                parent.meta['profile'] = 'C'
                spec = drift.PLANS['C']['A7']
                with self.assertRaisesRegex(ValueError, 'training split required'):
                    drift.fit(parent, dict(train), spec)
                model = drift.fit(parent, train, spec)
                thermal = deepcopy(model)
                inverse = thermal.meta['signal_v5'].pop('inverse_c')
                self.assertEqual('disagreement_scale' in inverse, name.endswith('risk'))
                clean = model.predict(train['x'])
                samples[-1, 17, 9] = 0
                mixed = training()
                x = mixed['x']
                with self.subTest(stage='inference'):
                    a7 = thermal.predict(x)
                    actual = model.predict(x)
                    self.assertTrue((clean[:-1] != a7[:-1]).any())
                    np.testing.assert_allclose(actual[:-1], clean[:-1], atol=1e-12, rtol=0)
                    self.assertEqual(actual[-1], a7[-1])
                with self.subTest(stage='training'):
                    fallback = drift.fit(parent, mixed, spec)
                    self.assertNotIn('inverse_c', fallback.meta['signal_v5'])
                    self.assertTrue(np.isfinite(fallback.predict(x)).all())


if __name__ == '__main__':
    unittest.main()
