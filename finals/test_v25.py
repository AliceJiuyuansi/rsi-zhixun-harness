"""C routing, out-of-sample review, cache and checkpoint contracts."""
from copy import deepcopy
from pathlib import Path
from importlib.util import module_from_spec, spec_from_file_location
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

from test_v24 import fleet, selector, np, Model, TrainingSplit
import thermal


def frozen(name):
    # The ver25 reviewer has one immutable readout. Exercise its own modules
    # and keep the ver26 discrete readout tests in a separate suite.
    path = Path(__file__).parent/"variants/lora_ver25/src"/(name+".py")
    spec = spec_from_file_location("v25_"+name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


state, drift = frozen("device_state"), frozen("drift")


class DeviceRouting(TestCase):
    def setUp(self):
        modules = patch.dict("sys.modules", device_state=state, drift=drift)
        modules.start()
        self.addCleanup(modules.stop)
        base, tr = fleet()
        self.base, self.train = base, tr
        tr["keys"] = [k.to_bytes(16, "big") for k in range(len(tr["y"]))]
        self.model = drift.fit(base, tr, state.INITIAL["A7"])
        self.h = self.model.meta["signal_v5"]
        self.raw = tr["x"][3:19:2].copy()
        self.split = TrainingSplit(x=drift.project(self.model, self.raw), y=tr["y"][3:19:2],
                                   projected=True, new=np.arange(8) >= 4, sha256="batch")

    def test_projection_is_frozen_and_independent(self):
        for spec in state.INITIAL.values():
            cold = drift.fit(self.base, self.train, spec)
            p = drift.project(cold, self.raw)
            self.assertEqual(p.shape, (8, state.WIDTH))
            for row, expected in zip(self.raw, p):
                np.testing.assert_allclose(drift.project(cold, row[None])[0], expected, atol=1.e-7)
            split = TrainingSplit(dict(self.split, x=p))
            child = drift.fit(cold, split, state.UPDATE["A7"])
            np.testing.assert_allclose(drift.project(child, self.raw), p)
            with TemporaryDirectory() as folder:
                f = Path(folder)/"model.npz"
                child.save(f)
                saved = Model.load(f)
                np.testing.assert_allclose(saved.predict(self.raw), child.predict(self.raw))
            with self.assertRaises(ValueError):
                drift.fit(child, split, state.UPDATE["A0"])

    def test_no_fit_from_audit_rows(self):
        with self.assertRaises(ValueError):
            state.fit(self.model, dict(self.split), state.UPDATE["A7"])
        copy = deepcopy(self.model.meta)
        child = state.fit(self.model, self.split, state.UPDATE["A7"])
        original = deepcopy(child.meta)
        val = dict(deepcopy(self.split))
        for change in (0., 100.):
            val["y"] += change
            _, result = drift.select_update("C", self.model, child, self.split,
                                            drift.measure(self.model, val), val)
            self.assertEqual(len(result["forward_rmse"]), 2)
            self.assertEqual(copy, self.model.meta)
            self.assertEqual(original, child.meta)
        self.split["x"][:, 6] = 0.
        with self.assertRaises(ValueError):
            state.fit(self.model, self.split, state.UPDATE["A0"])
        np.testing.assert_allclose(state.predict(child.meta["signal_v5"], self.split["x"]),
                                   self.split["x"][:, 5])

    def test_two_clocks_require_both_signals(self):
        p = self.split["x"][:4].copy()
        p[:, 1] = .05
        p[:, 4] = .75
        p[:, 7] = [-1., -.5, 5., 6.]
        y = np.array([28., 27., 10., 9.])
        self.assertNotIn("types", thermal.updates(self.h, p, np.full(4, 25.), "joint"))
        mixed = dict(self.h, **thermal.updates(self.h, p, y, "joint"))
        self.assertEqual([c["seen"] for c in mixed["types"].values()], [2, 2])
        next_state = thermal.updates(mixed, p[:2], y[:2], "joint")
        self.assertEqual(next_state["types"]["True"], mixed["types"]["True"])
        self.assertEqual(next_state["types"]["False"]["seen"], 4)
        np.testing.assert_allclose(state.predict(mixed, p)[::-1], state.predict(mixed, p[::-1]))

    def test_rejection_preserves_unconsumed_training_evidence(self):
        # Reordered file containing a consumed source row and two releases.
        unseen = [(500+k).to_bytes(16, "big") for k in range(8)]
        keys = unseen[5:]+self.train["keys"][:1]+unseen[:5]

        def read(path, *args, projection, **kwargs):
            current = keys if path == "train" else [b"audit"]
            projection["keys"] = current
            return dict(ids=current, sha256="test", x=np.zeros((len(current), state.WIDTH)),
                        y=np.arange(len(current)))

        data = type("Data", (), dict(train_path="train", validation_path="val"))
        with TemporaryDirectory() as folder, patch("drift.read_dataset", read):
            train, _ = drift.splits(self.model, data, Path(folder))
            self.assertEqual(int(train["new"].sum()), 8)
            train["x"][:, 6] = 1.
            child = state.fit(self.model, train, state.UPDATE["A7"])
            for model, n in ((self.model, 8), (child, 0)):
                result, _ = drift.splits(model, data, Path(folder))
                self.assertEqual(int(result["new"].sum()), n)

    def test_two_sources_have_no_signed_vote(self):
        cut = state.sections(self.train["y"])[2][0]
        train = TrainingSplit(dict(self.train))
        for name in ("x", "y", "keys"):
            train[name] = train[name][:cut]
        cold = state.fit(self.base, train, state.INITIAL["A7"])
        p = state.project(cold, self.raw)
        np.testing.assert_array_equal(p[:, 9], np.zeros(len(p)))
        np.testing.assert_allclose(p[:, 0], state.core.project(cold, self.raw)[:, 0])
        update = TrainingSplit(dict(self.split, x=p))
        child = state.fit(cold, update, state.UPDATE["A7"])
        val = dict(update)
        _, verdict = state.review(cold, child, update, drift.measure(cold, val), val)
        self.assertIsInstance(verdict["passed"], bool)

    def test_named_actions(self):
        for signal, menu, expected in (("init", state.INITIAL, {"typed", "pooled", "hold"}),
                                       ("update", state.UPDATE, {"joint", "offset", "hold"})):
            obs = dict(task="C", signal=signal, typed=True, choices=dict(menu, A8=None))
            self.assertEqual({selector.names(obs)[k] for k in obs["choices"]}, expected)


if __name__ == "__main__":
    main()
