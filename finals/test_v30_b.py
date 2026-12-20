"""B v30 tiled and streaming read equivalence, cache invalidation and v4 checks."""
import base64
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zlib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
from baselines.data import flatten, read_dataset, sha256
import ims_v30


def row(seed, compact=True):
    x = np.random.default_rng(seed).integers(-32768, 32768, 20480, dtype="<i2")
    payload = x.view(np.uint8).reshape(-1, 2).T.tobytes()
    data = dict(id=f"signal-{seed}", answer=100.-seed,
                inputs=dict(ims_i16le_planes=base64.b64encode(zlib.compress(payload)).decode(),
                            rms_recent=.3, rms_relative=1.2))
    return json.dumps(data, separators=(",", ":") if compact else None).encode()


class TiledIMS(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [row(n, n % 4 != 0) for n in range(11)]
        cls.file = b"\n".join(cls.rows)+b"\n"
        cls.features = np.array([flatten(json.loads(r)["inputs"], extend=True)[1] for r in cls.rows])
        cls.keys = [hashlib.sha256(r).digest()[:16] for r in cls.rows]

    def test_tiles_and_short_tail(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"b.jsonl"
            path.write_bytes(self.file)
            projection = dict(lookup={}, model=None)
            result = read_dataset(path, "regression", [], ims_v30.SCHEMA,
                                  extend=True, projection=projection)
        np.testing.assert_array_equal(result["x"], self.features)
        self.assertEqual(projection["keys"], self.keys)
        self.assertEqual(result["sha256"], sha256(self.file))
        self.assertEqual(result["cache_hits"], 0)
        self.assertEqual(result["ids"], [f"signal-{i}" for i in range(len(self.rows))])

    def test_exact_prefix_only(self):
        prev = b"\n".join(self.rows[:9])+b"\n"
        state = dict(model=object(), digest=sha256(prev),
                     lookup=dict(zip(self.keys[:9], self.features[:9, :2])))
        self.assertEqual(len(ims_v30._prefix(self.file, state["lookup"], state["digest"])[0]), 9)
        with patch("drift.project", side_effect=lambda model, x, *, serving=False: x[:, :2]) as project:
            outcome = ims_v30.read(self.file, state)
            self.assertEqual(outcome["cache_hits"], 9)
            np.testing.assert_array_equal(project.call_args.args[1], self.features[9:])
            np.testing.assert_array_equal(outcome["x"], self.features[:, :2])
            self.assertEqual(outcome["sha256"], sha256(self.file))
            reordered = b"\r\n".join(reversed(self.rows))
            self.assertFalse(ims_v30._prefix(reordered, state["lookup"], state["digest"])[0])
            outcome = ims_v30.read(reordered, state)
            self.assertEqual(outcome["cache_hits"], 9)
            np.testing.assert_array_equal(outcome["x"], self.features[::-1, :2])
            self.assertEqual(state["keys"], self.keys[::-1])
            edit = self.file.replace(b'"answer":99.', b'"answer":50.')
            outcome = ims_v30.read(edit, state)
            self.assertEqual(outcome["cache_hits"], 8)
            self.assertEqual(outcome["y"][1], 50.)
            np.testing.assert_array_equal(outcome["x"], self.features[:, :2])

    def test_empty_lines_and_escaped_payload(self):
        original = self.rows[1]
        escaped = original.replace(b"/", b"\\/")
        for line in (escaped, b" \n"+original, original+b"\n\n"):
            result = ims_v30.read(line, dict(model=None, lookup={}))
            np.testing.assert_array_equal(result["x"][0], self.features[1])

    def test_invalid_input(self):
        src = self.rows[1]
        for bad in (b"", src+b"\n"+src, src.replace(b'"answer":99.', b'"answer":-1.'),
                    src.replace(b'"id":', b'"id":1,"id":'),
                    src.replace(b'"rms_recent":0.3', b'"rms_recent":true'),
                    src.replace(b'"rms_recent":0.3', b'"rms_recent":1e400'),
                    src.replace(b'"ims_i16le_planes":"', b'"ims_i16le_planes":"!')):
            with self.assertRaises(ValueError):
                ims_v30.read(bad, dict(model=None, lookup={}))


if __name__ == "__main__":
    unittest.main()
