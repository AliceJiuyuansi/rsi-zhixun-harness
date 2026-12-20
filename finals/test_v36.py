"""Repeat-round integrity, action vocabulary, and RPC accounting."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import Mock

import test_v34 as old
import idle_v36
import selector


class Repeat(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "checkpoint.npz"
        self.rnd = SimpleNamespace(state_path=self.root, parent=SimpleNamespace(artifact_id="m1"),
            task=dict(task="regression", metric="rmse"), dataset_key="C",
            data=SimpleNamespace(train_path=self.root/"train", validation_path=self.root/"val"))
        def create(path, b):
            path.write_bytes(b)
            return "sha256:"+hashlib.sha256(b).hexdigest()
        self.record = dict(policy="lora_ver36", projection_bytes=20, val_n=5,
            metrics=dict(rmse=1.2), checkpoint=create(self.path, b"abc"),
            train=create(self.rnd.data.train_path, b"train"), val=create(self.rnd.data.validation_path, b"val"),
            sizes=dict(train=5, val=3))
        self.record["repeat"] = dict(profile="C", parent="m1", task="regression", metric="rmse",
            seed=2, baseline={}, trained_on=self.record["train"])
        self.source = self.root/"measured.json"
        self.source.write_text(json.dumps(self.record))

    def read(self):
        return idle_v36.receipt(self.rnd, self.path, "lora_ver36")

    def test_repeat_and_stale(self):
        self.assertEqual(self.read(), self.record)
        for path in (self.path, self.rnd.data.train_path, self.rnd.data.validation_path):
            before = path.read_bytes()
            path.write_bytes(b"x"*len(before))
            self.assertIsNone(self.read())
            path.write_bytes(before)
        self.rnd.parent.artifact_id = "m2"
        self.assertIsNone(self.read())
        self.rnd.parent.artifact_id = "m1"
        self.assertIsNone(idle_v36.receipt(self.rnd, self.path, "lora_ver35"))
        self.record["repeat"]["trained_on"] = None
        self.source.write_text(json.dumps(self.record))
        self.assertIsNone(self.read())
        self.source.write_text('{"policy": "lora_ver36",'+json.dumps(self.record)[1:])
        self.assertIsNone(self.read())

    def test_real_call_required(self):
        obs = dict(task="C", signal="hold", choices={"A8": None}, lean=True, word=True, robust=True)
        reply = SimpleNamespace(text="hold", response={}, call_id="local")
        model = Mock(return_value=reply)
        sdk = SimpleNamespace(model=model, max_output_tokens=40)
        calls = []
        action, error = selector.choose(sdk, obs, calls)
        self.assertFalse(error)
        self.assertEqual(action, "A8")
        self.assertEqual(model.call_args.kwargs["max_tokens"], 2)
        self.assertGreaterEqual(calls[0]["cpu_seconds"], 0.)
        model.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            selector.choose(sdk, obs, calls)
        self.assertEqual(model.call_count, 2)
        self.assertEqual(len(calls), 1)

    def test_release_menu(self):
        self.assertEqual(list(old.state.menu36({}, 0)), ["A1", "A13"])
        h = dict(innovation={})
        self.assertIn("A14", old.state.menu36(h, 4))
        self.assertNotIn("A14", old.state.menu36(h, 2))
        self.assertNotIn("A14", old.state.menu36(dict(h, posterior={}), 4))


if __name__ == "__main__":
    main()
