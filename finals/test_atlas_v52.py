"""Cold-start C trajectory selection and admission contract."""
from types import SimpleNamespace
from unittest import TestCase, main

from test_v13 import np, selector
import atlas_v52 as atlas
import device_state as ds


class Trajectory(TestCase):
    def setUp(self):
        rng = np.random.default_rng(52)
        x = rng.normal(0., .1, (61, 35))
        y = np.arange(60., -1., -1.)
        x[:, 6] = 1.
        x[:, 1] = x[:, 12] = x[:, 32] = (60.-y)/4.
        self.curves = atlas.library([(x, y), (x*1.1, y)], 1.)
        self.p = x[13:18]
        self.t = dict(x=x[:12:3], y=y[:12:3], new=np.ones(4, dtype=bool), projected=True)
        self.h = dict(atlas52=self.curves.tolist(), noise=1., typical=60.)

    def test_menu(self):
        self.assertTrue(atlas.eligible(self.h, self.t))
        self.assertFalse(atlas.eligible(dict(self.h, posterior={}), self.t))
        self.assertFalse(atlas.eligible(self.h, dict(self.t, y=np.ones(4))))
        ctx = atlas.evidence(self.curves, *atlas.batch(self.t), 1., 60.)
        obs = atlas.observation(ctx)
        msg, = selector.transfer_messages(obs)
        self.assertIn("prefix", msg["content"])
        names = selector.names(obs)
        for action in atlas.SPECS:
            def model(messages, **kw):
                return SimpleNamespace(text=names[action], call_id="test", response={})
            rnd = SimpleNamespace(model=model, max_output_tokens=10)
            self.assertEqual(selector.choose(rnd, obs, []), (action, None))

    def test_batch_independence(self):
        x, y = atlas.batch(self.t)
        for mode in atlas.MODES.values():
            model = atlas.prepare(self.curves, x, y, 1., mode)
            model["gain"] = 1.
            v = atlas.apply(model, self.p, np.ones(5))
            self.assertTrue(np.all((v > 0.) & (v <= 64.)))
            for j in range(5):
                self.assertAlmostEqual(v[j], atlas.apply(model, self.p[j:j+1], np.ones(1))[0])
            alien = self.p.copy()
            alien[:, 20:32] += 20.
            np.testing.assert_array_equal(atlas.apply(model, alien, v), v)

    def test_independent_readout_after_clock_veto(self):
        from unittest.mock import patch
        parent = SimpleNamespace(meta={"signal_v5": self.h})
        child = SimpleNamespace(meta={"signal_v5": dict(self.h, posterior={"n": 4})})
        verdict = dict(passed=False, validation=False, reason="clock")
        t = dict(self.t, sha256="release")
        val = dict(x=self.p, y=np.full(5, 45.), new=np.arange(5) == 4)
        with patch.object(ds, "predict", return_value=np.ones(5)):
            _, decision = atlas.review(parent, child, t, val, {"rmse": 50.}, verdict, "joint")
        h = child.meta["signal_v5"]
        self.assertTrue(decision["passed"] and decision["rate"]["overlay"])
        self.assertTrue(h["renewal"]["independent52"])
        self.assertNotIn("posterior", h)
        self.assertNotIn("renewal", self.h)
        self.assertNotIn("renewal", ds.durable(child).meta["signal_v5"])

    def test_veto_and_handoff(self):
        model = atlas.prepare(self.curves, *atlas.batch(self.t), 1., "joint")
        val = dict(y=np.full(5, 45.), new=np.arange(5) == 4)
        base = np.ones(5)
        self.assertEqual(atlas.admit(model, self.p, base, val, {"rmse": 0.}), (0., None))
        self.assertEqual(atlas.admit(model, self.p, base, val, {"rmse": 100.})[0], model["trust"])
        h = dict(posterior={"n": 4}, renewal=dict(gain=.5, observer52=model))
        parent = SimpleNamespace(meta={"signal_v5": h})
        stable = ds.durable(parent).meta["signal_v5"]
        self.assertEqual(stable, dict(posterior={"n": 4}, renewal=dict(gain=.5)))
        self.assertIn("observer52", h["renewal"])
        del h["posterior"]
        self.assertNotIn("renewal", ds.durable(parent).meta["signal_v5"])


if __name__ == "__main__":
    main()
