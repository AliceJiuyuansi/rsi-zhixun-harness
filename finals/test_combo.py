"""Check that every task in a combination retains its independently tested readout."""
import unittest
import numpy as np
from test_field_gas import candidate, flights, PACKAGES


class CombinationTest(unittest.TestCase):
    def checkpoint(self, name, task, action):
        rng = np.random.default_rng(531)
        stats = {}
        with candidate(name) as (gas, drift, Model):
            if task == 'C':
                x = np.vstack([np.r_[s.mean(0), gas.features(s, stats)] for s in flights(24)])
                width = 18
            else:
                x = rng.uniform(.5, 1.5, size=(24, 136))
                width = 8
            y = np.arange(len(x), 0, -1) * 4.
            parent = Model('regression', list(map(str, range(width))), [], x[:, :width], y)
            parent.meta['profile'] = task
            train = drift.TrainingSplit(x=x, y=y, condition=stats, sha256='unit')
            m = drift.fit(parent, train, drift.PLANS[task][action])
            head = m.meta['signal_v5']
            self.assertEqual('forward_half' in head, task == 'B' and action == 'A2')
            self.assertEqual('inverse_c' in head, task == 'C' and action == 'A7')
            return head['anchor'], m.predict(x)

    def test_independent_models(self):
        for arm in ('lab60_bgas', 'lab60_brisk'):
            with self.subTest(arm=arm):
                self.assertIn(arm, PACKAGES)
                for task, actions, ref in [('B', ('A0', 'A2'), 'lab60_f50'),
                                           ('C', ('A0', 'A7'), arm.replace('lab60_b', 'lab60_'))]:
                    for action in actions:
                        with self.subTest(task=task, action=action):
                            a, p = self.checkpoint(arm, task, action)
                            b, q = self.checkpoint(ref, task, action)
                            self.assertEqual(a, b)
                            np.testing.assert_array_equal(p, q)


if __name__ == '__main__':
    unittest.main()
