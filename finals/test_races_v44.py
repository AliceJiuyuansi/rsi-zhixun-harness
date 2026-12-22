"""A periodic race evidence, health protection and label permutations."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
import signals


class RaceTests(unittest.TestCase):
    def test_race_evidence_and_guard(self):
        x = np.zeros((5, 96))
        x[:, 64:80] = np.log(100.)
        x[:3, 80+8] = np.log(8.)
        x[3:, 80+13] = np.log(8.)
        x[2, 64:80] = 0.
        logits = np.eye(4)[[1, 0, 1, 3, 2]]*.3
        old = logits.copy()

        def solve(scores, race):
            return signals.mix_orders(x, scores, np.zeros((16, 4)), np.zeros(4),
                                      1., 1., race)

        result = solve(logits, [1, 2, 3])
        np.testing.assert_array_equal(logits, old)
        np.testing.assert_array_equal(result.argmax(1), [3, 0, 1, 1, 2])
        perm = [3, 2, 0, 1]
        shifted = solve(logits[:, perm], [perm.index(i) for i in (1, 2, 3)])
        np.testing.assert_allclose(shifted, result[:, perm], rtol=0, atol=1.e-12)

    def test_release_audit(self):
        import a_fast
        import test_v25_a
        case = test_v25_a.CheckedAppend()
        case.setUp()
        self.addCleanup(case.doCleanups)
        head = case.parent.meta["signal_v5"]
        # Small synthetic fits omit the class-order model.
        if "orders" not in head:
            head["orders"] = dict(projection=np.zeros((16, 4)).tolist(), offset=[0.]*4,
                                  separation=.1, order_gap=.1, race=[1, 2, 3])
        case.add(case.train, case.row("extra", 2))
        case.add(case.val, case.row("bad", 1, 2))
        report = {}
        self.assertIsNone(a_fast.extend_ceiling(case.parent, case.files, case.root, case.digest, report))
        self.assertEqual(report["race_audit"]["n"], 1)
        self.assertEqual(set(report["race_audit"]["errors"]), set(case.classes))
        self.assertNotIn("extra", str(report))
        self.assertIn("race", head["orders"])

    def test_ball_requires_independent_support(self):
        x = np.zeros((1, 96))
        x[:, 64:80] = np.log(100.)
        x[:, 80+13] = np.log(8.)
        logits = np.array([[0., 0., .3, 0.]])
        weights = np.zeros((16, 4))
        for gap, expected in [(1., 2), (1.8, 1)]:
            scores = signals.mix_orders(x, logits, weights, np.array([0., gap, 0., 0.]),
                                       1., 1., [1, 2, 3])
            self.assertEqual(scores.argmax(), expected)


if __name__ == "__main__":
    unittest.main()
