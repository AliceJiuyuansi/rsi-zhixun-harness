"""A-only v25 append, integrity and re-entry checks on synthetic CWRU waveforms."""
import base64
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT/"src"))
sys.path.insert(0, str(ROOT/"training"))
import a_fast
from baselines.data import read_dataset
from baselines.model import Model, checkpoint_digest
import decision
from evidence import TrainingSplit
import signals


class CheckedAppend(unittest.TestCase):
    def row(self, key, label, answer=None):
        t = np.arange(1024.)
        signal = np.sin((17+48*label)*t*np.pi/512.) + .002*np.cos(.423*t)
        encoded = base64.b64encode(signal.astype("<f8").tobytes()).decode("ascii")
        return dict(id=key, inputs={"cwru_f64le": encoded},
                    answer=self.classes[label if answer is None else answer])

    @staticmethod
    def add(path, row):
        with path.open("a") as stream:
            stream.write(json.dumps(row)+"\n")

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.classes = ["Normal", "Inner", "Ball", "Outer"]
        self.train, self.val = self.root/"train.jsonl", self.root/"val.jsonl"
        self.files = SimpleNamespace(train_path=self.train, validation_path=self.val)
        for i in range(4):
            self.add(self.train, self.row(f"t{i}", i))
            self.add(self.val, self.row(f"v{i}", i))
        data = read_dataset(self.train, "classification", self.classes)
        self.cpu = Model("classification", data["paths"], self.classes, data["x"], data["y"])
        self.cpu.meta["profile"] = "A"
        train, val = a_fast.splits(self.cpu, self.files, self.root)
        self.parent = signals.fit(self.cpu, train, signals.PLANS["A"]["A0"])
        self.model = self.root/"m.npz"
        self.parent.save(self.model)
        self.digest = checkpoint_digest(self.model)
        baseline = signals.measure(self.parent, val)
        self.assertEqual(baseline["macro_f1"], 1.)
        self.receipt = self.root/"measured.json"
        self.save(dict(metrics=baseline, val_n=len(val["y"]), train=train["sha256"], val=val["sha256"]))

    def save(self, doc):
        sizes = dict(train=self.train.stat().st_size, val=self.val.stat().st_size)
        self.receipt.write_text(json.dumps(dict(doc, sizes=sizes, checkpoint=self.digest, policy=decision.VERSION)))

    def extend(self):
        return a_fast.extend_ceiling(self.parent, self.files, self.root, self.digest)

    def test_equal_to_full_remeasurement(self):
        for stage in range(3):
            self.add(self.train, self.row(f"t+{stage}", 2))
            self.add(self.val, self.row(f"v+{stage}", 1))
            with patch.object(signals, "features", wraps=signals.features) as features:
                got = self.extend()
                self.assertEqual(features.call_count, 1)
            self.assertEqual(got["appended_validation"], 1)
            self.assertEqual(got["val_n"], 5+stage)
            self.assertFalse(list(self.root.glob("*-cwru-*.npz")))
            reference = self.root/"reference"
            reference.mkdir(exist_ok=True)
            train, val = signals.splits(self.cpu.meta, self.files, reference)
            self.assertEqual(got["train"], train["sha256"])
            self.assertEqual(got["val"], val["sha256"])
            self.assertEqual(got["metrics"], signals.measure(self.parent, val))
            self.save(got)

    def test_new_miss_restores_training(self):
        self.add(self.train, self.row("fresh", 3))
        self.add(self.val, self.row("miss", 3, 1))
        self.assertIsNone(self.extend())
        train, val = a_fast.splits(self.parent, self.files, self.root)
        self.assertIsInstance(train, TrainingSplit)
        self.assertEqual(train["x"].shape, (5, 102))
        self.assertLess(signals.measure(self.parent, val)["macro_f1"], 1.)
        signals.fit(self.parent, train, signals.PLANS["A"]["A0"])
        self.assertRaises(ValueError, signals.fit, self.parent, val, signals.PLANS["A"]["A0"])

    def test_reordered_or_modified_prefix_and_invalid_cache(self):
        original = self.train.read_bytes()
        self.train.write_bytes(b"".join(original.splitlines(keepends=True)[::-1]))
        self.assertIsNone(self.extend())
        self.train.write_bytes(original)
        self.assertIsNone(a_fast.extend_ceiling(self.parent, self.files, self.root, "other"))
        self.assertIsNone(a_fast.extend_ceiling(self.cpu, self.files, self.root, self.digest))
        (self.root/a_fast.INDEX).write_bytes(b"corrupt")
        self.assertIsNone(self.extend())

    def test_validation_overlap_and_duplicate_ids(self):
        for source, target in (("t1", self.val), ("v2", self.train), ("v2", self.val)):
            old = target.read_bytes()
            self.add(target, self.row(source, 3))
            self.assertRaises(ValueError, self.extend)
            self.assertRaises(ValueError, a_fast.splits, self.parent, self.files, self.root)
            target.write_bytes(old)
        for path in (self.val, self.train):
            self.add(path, self.row("new-duplicate", 2))
        self.assertRaises(ValueError, self.extend)

    def test_new_training_schema_and_signal_checked_on_hold(self):
        old = self.train.read_bytes()
        for inputs in ({"cwru_f64le": "bad"}, {"rul": 9}, {"cwru_f64le":
                       base64.b64encode(np.full(1024, np.nan, dtype="<f8").tobytes()).decode("ascii")}):
            self.add(self.train, dict(self.row("new", 2), inputs=inputs))
            self.assertRaises(ValueError, self.extend)
            self.train.write_bytes(old)
        self.add(self.train, dict(self.row("new", 2), answer="unknown"))
        self.assertRaises(ValueError, self.extend)

    def test_real_sdk_reenters_fit_after_a_miss(self):
        from replay_host import LocalRun
        host = LocalRun(self.root, "A", "scripted", self.model, self.train, self.val)
        def choose(frame):
            menu = json.loads(frame["messages"][-1]["content"])["choices"]
            return next(k for k in ("balanced", "light", "regularized", "hold") if k in menu)
        first = host.step(choose)["configuration"]
        self.assertEqual(first["completed_trial_steps"], 0)
        self.add(self.train, self.row("new-1", 2))
        self.add(self.val, self.row("fresh", 3))
        clean = host.step(choose)["configuration"]
        self.assertEqual((clean["before"], clean["choice"], len(host.queries)), (1., "A8", 1))
        self.assertTrue(clean["reused_measurement"])
        self.add(self.train, self.row("new-2", 3))
        self.add(self.val, self.row("miss", 2, 3))
        trial = host.step(choose)["configuration"]
        self.assertLess(trial["before"], 1.)
        self.assertEqual(trial["completed_trial_steps"], 1)
        self.assertEqual(len(host.queries), 1)


if __name__ == "__main__":
    unittest.main()
