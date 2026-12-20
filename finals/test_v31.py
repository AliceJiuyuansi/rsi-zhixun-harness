"""B ver31. Forecast horizon, cohort gates, cache and raw v4 single-sample contracts."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
import json

import numpy as np
from test_v30_b import row, flatten
import bearing_v31 as b
import drift
import ims
from baselines.model import Model
from evidence import TrainingSplit


def projection():
    x = np.zeros((48, b.WIDTH))
    x[:, 0] = 800.
    x[:, 2] = np.tile(np.linspace(.11, .12, 16), 3)
    x[:, 3:] = np.repeat([0., 8., 12.], 16)[:, None]
    groups = np.repeat([1, 2, 3], 16).astype(np.int16)
    return TrainingSplit(x=x, y=800.-np.arange(48)*10., new=groups == 3,
                         cohort=groups, projected=True, sha256="test")


def frozen():
    return SimpleNamespace(meta=dict(profile="B", signal_v5=dict(
        bearing=True, transfer=9, anchor="spectral", max_rul=2100., forward_half=0.)))


class Bearing(TestCase):
    def test_speed_and_parent_immutability(self):
        tr = projection()
        stable = frozen()
        h = b.fit(stable, tr, b.UPDATE["A2"]).meta["signal_v5"]
        self.assertNotIn("clock_b", stable.meta["signal_v5"])
        m = h["clock_b"]
        self.assertEqual(m["speed"], 160.)
        self.assertEqual(len(m["old"]), 2)
        self.assertIsNotNone(m["contrast"])
        self.assertAlmostEqual(np.median(b.read(h, tr["x"][-16:])), 405.-160.)
        self.assertAlmostEqual(np.median(b.read(h, tr["x"][-16:], False)), 405.)
        self.assertAlmostEqual(np.median(b.read(h, tr["x"][:16])), 725.)
        off = tr["x"][:2].copy()
        off[:, 1] = 1.
        np.testing.assert_equal(b.read(h, off), off[:, 0])
        with self.assertRaises(ValueError):
            b.fit(stable, dict(tr), b.UPDATE["A2"])
        with self.assertRaises(ValueError):
            b.fit(stable, tr, dict(method="unknown"))
        tr["y"][-16:] += 500.
        self.assertFalse(b.release(h, tr)[-1])

    def test_history_cannot_hide_in_source(self):
        tr = projection()
        p = frozen()
        child = b.fit(p, tr, b.UPDATE["A2"])
        x = np.zeros((2020, b.WIDTH))
        x[:, 0] = 800.
        x[:2000, 1] = 1.
        x[2000:] = tr["x"][-1]
        y = np.r_[np.full(2000, 2000.), np.full(10, 800.), np.full(10, 405.)]
        groups = np.repeat([0, 1, 3], [2000, 10, 10])
        val = dict(x=x, y=y, cohort=groups, new=groups == 3)
        before = drift.measure(p, val)
        after, review = b.review(p, child, tr, before, val)
        self.assertLess(after["rmse"], 1.02*before["rmse"])
        self.assertEqual(review["reason"], "history")
        self.assertFalse(review["passed"])
        prev = json.dumps(child.meta)
        y[2000:2010] = 405.
        _, ok = b.review(p, child, tr, drift.measure(p, val), val)
        self.assertTrue(ok["passed"])
        self.assertEqual(json.dumps(child.meta), prev)
        x[2000:2010, 0] = 405.
        measured, reduced = b.review(p, child, tr, drift.measure(p, val), val)
        self.assertEqual(reduced["rejected_full"], "history")
        self.assertEqual(reduced["fraction"], .5)
        self.assertTrue(reduced["passed"])
        self.assertEqual(measured, drift.measure(child, val))
        tr["new"][:-3] = False
        fallback = b.fit(child, tr, b.UPDATE["A0"])
        _, stop = b.review(child, fallback, tr, drift.measure(child, val), val)
        self.assertEqual(stop["reason"], "unreliable")

    def test_persisted_cohorts(self):
        tr = projection()
        with TemporaryDirectory() as tmp:
            for is_train in [True, False]:
                item = TrainingSplit(tr) if is_train else dict(tr)
                keys = [i.to_bytes(16, "big") for i in range(48)]
                item.update(file=Path(tmp)/"test.npz", keys=keys)
                item["cohort"] = np.where(tr["cohort"]==1, 0, tr["cohort"])
                drift.save_projection(frozen(), (item,))
                cohort = {}
                cache, fresh, token = drift._lookup(item["file"], "spectral", b.WIDTH, cohort)
                self.assertEqual(token, "test")
                self.assertEqual(fresh, set(keys[-16:]))
                np.testing.assert_equal(list(cohort.values()), item["cohort"])
                np.testing.assert_equal(np.array(list(cache.values()))[16:], tr["x"][16:])
                self.assertFalse(drift._lookup(item["file"], "wrong", b.WIDTH, {})[0])

    def test_single_query_matches_batch_after_reload(self):
        inputs = [json.loads(row(i))["inputs"] for i in range(32)]
        x = np.array([flatten(v, extend=True)[1] for v in inputs])
        t = TrainingSplit(x=x, y=np.linspace(2100., 0., len(x)), sha256="cold")
        p = Model("regression", ims._SCHEMA, [], x[:, :8], t["y"])
        p.meta["profile"] = "B"
        m = drift.fit(p, t, drift.PLANS["B"]["A2"])
        tr = projection()
        z = drift.project(m, x)
        tr["x"][:, 1] = z[0, 1]
        tr["x"][:, 2] += z[0, 2]-.115
        tr["x"][:, 3:] += z[0, 3:]-12.
        inputs[-1]["rms_relative"] *= .25
        x[-1, 7] *= .25
        for k, fraction in zip(b.UPDATE, [1., .5, 0.]):
            n = b.fit(m, tr, b.UPDATE[k])
            n.meta["signal_v5"]["clock_b"]["fraction"] = fraction
            with TemporaryDirectory() as tmp:
                path = Path(tmp)/"checkpoint.npz"
                n.save(path)
                q = Model.load(path)
            values = [ims.predict(q, i) for i in inputs]
            np.testing.assert_allclose(values, q.predict(x), rtol=1.e-10, atol=1.e-8)
            self.assertEqual(values, [ims.predict(q, i) for i in reversed(inputs)][::-1])


if __name__ == "__main__":
    main()
