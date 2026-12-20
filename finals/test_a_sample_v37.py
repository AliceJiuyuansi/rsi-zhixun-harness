"""A representative budget, full-file identity and validation separation."""
import base64
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
import a_fast
import a_sample_v37
from baselines.data import CW_SCHEMA


class SampleTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = SimpleNamespace(train_path=self.root/"train", validation_path=self.root/"val")
        self.parent = SimpleNamespace(meta=dict(task="classification", profile="A",
                                               classes=["N", "F"], paths=CW_SCHEMA))
        self.rows = [self.row(i) for i in range(80)]
        self.data.train_path.write_text("".join(self.rows))
        self.data.validation_path.write_text("".join(self.row(i) for i in range(80, 88)))

    @staticmethod
    def row(i, constant=False):
        x = (i+1)*np.sin(np.arange(1024.)*(i+1)*.005)
        if constant:
            x.fill(0.)
        inputs = {"cwru_f64le": base64.b64encode(x.astype("<f8").tobytes()).decode()}
        return json.dumps(dict(id=str(i), inputs=inputs, answer="F" if i % 2 else "N"))+"\n"

    def sampled(self):
        return a_sample_v37.splits(self.parent, self.data, self.root)

    def test_full_integrity_and_training_only_selection(self):
        full, audit = a_fast.splits(self.parent, self.data, self.root)
        seal = (self.root/a_fast.INDEX).read_bytes()
        train, val = self.sampled()
        self.assertEqual(train["sampling"]["fit_by_class"], [10, 10])
        self.assertEqual(train["sha256"], "sha256:"+sha256(self.data.train_path.read_bytes()).hexdigest())
        self.assertEqual((self.root/a_fast.INDEX).read_bytes(), seal)
        np.testing.assert_array_equal(train["x"], full["x"][list(map(int, train["ids"]))])
        np.testing.assert_array_equal(val["x"], audit["x"])
        self.data.validation_path.write_text(self.row(111))
        updated, _ = self.sampled()
        np.testing.assert_array_equal(updated["x"], train["x"])
        self.data.train_path.write_text("".join(reversed(self.rows)))
        reordered, _ = self.sampled()
        self.assertEqual(set(reordered["ids"]), set(train["ids"]))
        self.assertNotEqual(reordered["sha256"], train["sha256"])

    def test_discarded_rows_are_still_checked(self):
        train, _ = self.sampled()
        i = next(i for i in range(80) if str(i) not in train["ids"])
        self.data.validation_path.write_text(self.rows[i])
        self.assertRaises(ValueError, self.sampled)
        self.data.validation_path.write_text(self.row(80))
        self.rows[i] = self.row(i, constant=True)
        self.data.train_path.write_text("".join(self.rows))
        self.assertRaises(ValueError, self.sampled)

    def test_small_classes_preserved(self):
        self.data.train_path.write_text("".join(self.rows[:8]))
        train, _ = self.sampled()
        self.assertEqual(train["sampling"]["fit_by_class"], [4, 4])


if __name__ == "__main__":
    unittest.main()
