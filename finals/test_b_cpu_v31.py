"""Verify full B input reads for SDK re-evaluation, independent of training state."""
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zlib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
from baselines.data import flatten, read_dataset
import ims_v30


def example(i):
    x = np.random.default_rng(i).integers(-20000, 20000, 20480, dtype="<i2")
    raw = x.view(np.uint8).reshape(-1, 2).T.tobytes()
    return dict(id=f"b-{i}", inputs=dict(ims_i16le_planes=b64encode(zlib.compress(raw)).decode(),
                                        rms_recent=.2, rms_relative=.95), answer=i*10.)


class FullBRead(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"sample.jsonl"
        self.rows = [example(i) for i in range(9)]
        self.raw = b"\r\n".join(json.dumps(row, separators=(",", ":") if i%2 else None).encode()
                              for i, row in enumerate(self.rows))
        self.path.write_bytes(self.raw)

    def read(self, **options):
        return read_dataset(self.path, "regression", [], list(ims_v30.SCHEMA), **options)

    def test_full_read(self):
        expected = [flatten(r["inputs"], extend=True)[1] for r in self.rows]
        with patch.object(ims_v30, "read", wraps=ims_v30.read) as tiled:
            result = self.read(extend=True)
            tiled.assert_called_once()
            view = tiled.call_args.args[1]
            self.assertIsNone(view["model"])
            self.assertFalse(view["lookup"])
            self.assertTrue(view["full"])
        self.assertEqual(result["cache_hits"], 0)
        self.assertEqual(result["paths"], ims_v30.SCHEMA)
        self.assertEqual(result["sha256"], "sha256:"+sha256(self.raw).hexdigest())
        self.assertEqual(result["ids"], [r["id"] for r in self.rows])
        np.testing.assert_array_equal(result["x"], expected)
        np.testing.assert_array_equal(result["y"], [r["answer"] for r in self.rows])
        cacheable = dict(model=None, lookup={})
        other = self.read(extend=True, projection=cacheable)
        self.assertEqual(len(cacheable["keys"]), len(self.rows))
        self.assertTrue(all(isinstance(k, bytes) and len(k) == 16 for k in cacheable["keys"]))
        for key in ("x", "y"):
            np.testing.assert_array_equal(result[key], other[key])
        for key in ("ids", "paths", "sha256"):
            self.assertEqual(result[key], other[key])

    def test_preserve_starter_and_cache_contracts(self):
        cache = self.path.with_suffix(".npz")
        with patch.object(ims_v30, "read", side_effect=AssertionError("unexpected tiled read")):
            matrix = self.read(extend=False)["x"]
            first = self.read(extend=True, cache=cache)
            second = self.read(extend=True, cache=cache)
            inferred = read_dataset(self.path, "regression", [], extend=True)
            with_stats = self.read(extend=True, stats={})
            self.assertEqual(matrix.shape, (len(self.rows), 8))
            np.testing.assert_array_equal(matrix, first["x"][:, :8])
            np.testing.assert_array_equal(second["x"], first["x"])
            self.assertEqual(second["cache_hits"], len(self.rows))
            for raw in (inferred, with_stats):
                np.testing.assert_array_equal(raw["x"], first["x"])
                self.assertEqual(raw["paths"], first["paths"])
                self.assertEqual(raw["cache_hits"], 0)
            with self.assertRaises(ValueError):
                read_dataset(self.path, "regression", [], list(reversed(ims_v30.SCHEMA)), extend=True)

    def test_validation_rechecked(self):
        line = self.raw.splitlines()[1]
        self.path.write_bytes(line)
        self.assertEqual(self.read(extend=True)["x"].shape, (1, 136))
        for bad in (line+b"\n"+line, line.replace(b'"id":', b'"id":null,"id":'),
                    line.replace(b'"inputs":{', b'"inputs":{"extra":1,'),
                    line.replace(b'"answer":10.0', b'"answer":-1.0'),
                    line.replace(b'"rms_recent":0.2', b'"rms_recent":false'),
                    line.replace(b'"rms_relative":0.95', b'"rms_relative":1e400'),
                    line.replace(b'"ims_i16le_planes":"', b'"ims_i16le_planes":"!')):
            self.assertNotEqual(line, bad)
            self.path.write_bytes(bad)
            with self.assertRaises(ValueError):
                self.read(extend=True)


if __name__ == "__main__":
    unittest.main()
