"""Synthetic v4 flights for the cold-start innovation and deployed C scorer."""
import base64
from copy import deepcopy
from unittest import TestCase, main

from test_v30 import waveform, flatten, np, state, drift, Model, TrainingSplit
from baselines.predict import predict
import innovation_v33 as innovation
import signals


def flight(raw, remaining, rng):
    s = raw*(1.+rng.normal(0., .001, raw.shape))
    s[:, [6, 7, 8, 12, 14, 16, 17]] *= 1.+np.exp(-.15*remaining)*np.linspace(.02, .10, 7)
    return dict(flight_f64le=base64.b64encode(s.astype("<f8").tobytes()).decode(),
                sample_count=10329)


class Innovation(TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(33)
        raw = waveform()
        y = np.concatenate([np.arange(n, -1., -1.) for n in (21, 25, 29)])
        stats, rows = {}, []
        for remaining in y:
            paths, row = flatten(flight(raw, remaining, rng), extend=True, stats=stats)
            rows.append(row)
        x = np.asarray(rows)
        cls.train = TrainingSplit(x=x, y=y, sha256="source", condition=stats)
        start = Model("regression", paths, [], x[:, :18], y)
        start.meta["profile"] = "C"
        cls.model = state.fit(start, cls.train, state.INITIAL["A1"])
        cls.h = cls.model.meta["signal_v5"]
        cls.inputs = [flight(raw, r, rng) for r in (27, 22, 20, 16, 11, 8, 3, 0)]
        cls.x = np.asarray([flatten(row, extend=True)[1] for row in cls.inputs])
        cls.p = state.project(cls.model, cls.x)

    def release(self):
        return TrainingSplit(x=self.p[:4].copy(), y=np.arange(26., 22., -1.),
                             new=np.ones(4, bool), sha256="release", projected=True)

    def test_source_only(self):
        groups = state.sections(self.train["y"])
        for split in (dict(self.train), self.release()):
            with self.assertRaises(ValueError):
                innovation.fit(self.h, split, groups)
        self.assertIn("bypass_rhs", self.train["condition"])
        self.assertEqual(self.h["innovation"], innovation.fit(self.h, self.train, groups))

    def test_cold_without_target_labels(self):
        self.assertNotIn("posterior", self.h)
        self.assertEqual(self.p.shape, (8, 18))
        self.assertGreater(np.max(np.abs(self.p[:, 17])), 0.)
        base = state.life.cold(self.h, self.p)
        expected = np.clip(base+self.p[:, 17], 0., self.h["max_rul"])
        np.testing.assert_allclose(state.predict(self.h, self.p), expected)
        p = self.p.copy()
        p[:, 6] = 0.
        p[:, 17] = 100.
        np.testing.assert_array_equal(state.predict(self.h, p), p[:, 5])
        with self.assertRaises(ValueError):
            state.predict(self.h, self.p[:, :-1])

    def test_dynamic_features_are_enabled_only_as_needed(self):
        p = self.p[:1].copy()
        p[0, [4, 7, 9]] = [.8, 0., 1.]
        off = (False, False, False)
        self.assertEqual(innovation.active(p, off), (True, True, True))
        p[0, 7] = 7.
        self.assertEqual(innovation.active(p, off), (True, False, False))
        p[0, 4] = .3
        self.assertEqual(innovation.active(p, off), off)
        self.assertEqual(innovation.active(p, (False, True, False)), (False, True, False))

    def test_posterior_excludes_cold_innovation(self):
        before = deepcopy(self.h)
        a, b = self.release(), self.release()
        b["x"][:, 17] += 100.
        changed = self.p.copy()
        changed[:, 17] -= 100.
        for key in ("A1", "A7"):
            h, other = [state.fit(self.model, train, state.UPDATE[key]).meta["signal_v5"]
                        for train in (a, b)]
            self.assertIn("posterior", h)
            self.assertEqual(h, other)
            np.testing.assert_array_equal(state.predict(h, self.p), state.predict(h, changed))
        self.assertEqual(self.h, before)

    def test_deployed_score_matches_single_flights(self):
        val = dict(x=self.x, y=np.arange(len(self.x), dtype=float), new=np.arange(len(self.x)) >= 4)
        cached = drift.project(self.model, self.x, serving=True)
        self.assertGreater(np.max(np.abs(cached-self.p)), 1.e-8)
        child = state.fit(self.model, self.release(), state.UPDATE["A1"])
        for model in (self.model, child):
            online = np.array([predict(model, row)["outputs"]["value"] for row in self.inputs])
            np.testing.assert_allclose(drift.corrected(model.meta, cached), online, atol=1.e-9, rtol=0.)
            rmse = np.sqrt(np.mean((online-val["y"])**2))
            self.assertAlmostEqual(signals.measure(model, val)["rmse"], rmse, places=9)
            projected = dict(val, x=cached, projected=True)
            self.assertAlmostEqual(signals.measure(model, projected)["rmse"], rmse, places=9)


if __name__ == "__main__":
    main()
