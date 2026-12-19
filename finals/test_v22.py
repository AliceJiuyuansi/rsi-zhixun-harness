"""Regression checks for C cold routing, stalled references and B retry budgets."""
from types import SimpleNamespace
from copy import deepcopy
import unittest

from test_v13 import np, TrainingSplit, selector
import fleet
import routing
import trajectory


class Cold(unittest.TestCase):
    def test_supported_direction(self):
        p = np.full(6, 65.)
        sig = np.full_like(p, -.01)
        sig[-1] = .05
        curves = np.array([[46., 50., 74.], [51., 78., 81.], [45., 48., 51.],
                           [75., 78., 81.], [53., 65., 78.], [46., 50., 74.]])
        result = routing.bracket(p, sig, p, p, curves, np.full_like(p, .77), curves)
        self.assertGreater(result[0], p[0])
        self.assertLess(result[1], p[1])
        np.testing.assert_array_equal(result[2:], p[2:])
        np.testing.assert_allclose(result, routing.bracket(p, sig, p, p, curves[:, ::-1], np.full_like(p, .77), curves))
        for i in range(len(p)):
            j = slice(i, i+1)
            np.testing.assert_allclose(result[j], routing.bracket(p[j], sig[j], p[j], p[j], curves[j], np.array([.77]), curves[j]))
        h = np.full_like(p, .77)
        np.testing.assert_array_equal(p, routing.bracket(p, sig, p, p, curves[:, :2], h, curves))
        np.testing.assert_array_equal(p, routing.bracket(p, np.abs(sig), p, p, curves, h, curves))
        # A high vote alone cannot extrapolate beyond gas-line support.
        lines = np.clip(curves, 0., 60.)
        self.assertEqual(p[0], routing.bracket(p, sig, p, p, curves, h, lines)[0])
        # Divergent estimates cannot extend life even if their average supports it.
        opposite = np.full_like(curves, 80.)
        conflict = np.tile([50., 67., 74.], (len(p), 1))
        self.assertLess(routing.bracket(p, sig, p, p, curves, h, conflict)[0], p[0])
        np.testing.assert_array_equal(p, routing.bracket(p, sig, p, p, curves, h, curves[:, :2]))
        self.assertEqual(p[0], routing.bracket(p, sig, p, p, curves, h, opposite)[0])
        low = np.full(6, 32.)
        np.testing.assert_array_equal(low, routing.bracket(low, sig, low, low, curves, np.full_like(low, .8), curves))

    def test_stall_requires_double_evidence(self):
        head = dict(trajectories=2, max_rul=90., fleet=dict(curves=dict(length=80., half_iqr=4.)))
        x = np.tile([64., -.04, 71., 70., 67., 72.], (4, 1))
        split = TrainingSplit(projected=True, x=x, y=np.array([60., 58., 56., 54.]),
                              new=np.ones(4, bool), sha256="synthetic")
        spec = dict(method="envelope", strength=.9)
        trajectory.update(head, split, spec)
        self.assertIn("confidence", head["outlook"])
        self.assertLess(trajectory.read(head, x)[0], 60.)
        without = deepcopy(head)
        without["outlook"].pop("confidence")
        np.testing.assert_array_equal(trajectory.read(head, x, persistent=True), trajectory.read(without, x, persistent=True))
        far = x.copy()
        far[:, 0] -= 25.
        np.testing.assert_array_equal(trajectory.read(head, far), trajectory.read(without, far))
        x[:, 0] = [70., 67., 64., 61.]
        trajectory.update(head, split, spec)
        self.assertNotIn("confidence", head["outlook"])
        x[:, 0] = 64.
        x[1, 3] = 50.
        trajectory.update(head, split, spec)
        self.assertNotIn("confidence", head["outlook"])
        self.assertFalse(any("confidence" in q for q in head["bank"]))

    def test_cold_only_column_cannot_choose_long_term_branch(self):
        head = dict(trajectories=2, cold_readout=True, max_rul=90.,
                    fleet=dict(mode="cautious", curves=dict(length=80., half_iqr=4.)))
        x = np.tile([64., -.04, 62., 60., 61., 62., 70.], (4, 1))
        data = TrainingSplit(projected=True, x=x, y=np.array([71., 70., 69., 68.]),
                             new=np.ones(4, bool), sha256="synthetic")
        np.testing.assert_array_equal(trajectory.read(head, x), x[:, -1])
        np.testing.assert_array_equal(trajectory.read(head, x, persistent=True), x[:, 3])
        self.assertTrue(trajectory.choose_alignment(head, data)["aligned"])
        trajectory.update(head, data, dict(method="envelope", strength=.9))
        self.assertEqual(len(head["bank"][0]["offsets"]), 2)
        before = trajectory.read(head, x)
        x[:, -1] = 0.
        np.testing.assert_array_equal(trajectory.read(head, x), before)
        self.assertRaises(ValueError, trajectory.read, head, x[:, :-1])

    def test_temporary_progress(self):
        head = dict(cold_readout=True, bank=[dict(center=-.01, level=65., span=14., gain=.12)],
                    max_rul=90., bridge=dict(target=50., centre=65., slope=.7, stride=12.,
                                             error=-1., consistent=0.))
        x = np.array([[65., -.01, 63., 55.], [65., -.01, 63., 70.]])
        original = np.full(2, 62.)
        old = fleet.adjust(dict(head, cold_readout=False), x, original)
        new = fleet.adjust(head, x, original)
        self.assertLess(new[0], old[0])
        self.assertEqual(new[1], old[1])
        self.assertEqual(head["bank"][0]["gain"], .12)
        head["bank"][0]["center"] = .01
        np.testing.assert_array_equal(fleet.adjust(head, x, original),
                                      fleet.adjust(dict(head, cold_readout=False), x, original))

    def test_retry_protocol(self):
        obs = dict(task="B", choices={"A0": {}, "A8": None}, signal="update", route=True,
                   robust=True, voluntary=True, word=True, new=5, train_error=[-2., .6], outlook=1.)
        limits = []
        def respond(msg, **kwargs):
            limits.append(kwargs["max_tokens"])
            return SimpleNamespace(text="shrink", response={}, call_id="test")
        rnd = SimpleNamespace(max_output_tokens=40, model=respond)
        self.assertEqual(selector.choose(rnd, obs, []), ("A0", None))
        obs.update(failed=["A2"])
        self.assertEqual(selector.choose(rnd, obs, []), ("A0", None))
        self.assertEqual(limits, [40, 10])


if __name__ == "__main__":
    unittest.main()
