"""Exercise flight prefix reuse, invalidation and metadata checks with synthetic rows."""
import base64
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
from baselines import data
import drift


def flight(i):
    matrix = np.full((512, 18), 100.+i, dtype="<f8")
    # Exercise a valid gas path without using any released ID or measurement.
    matrix[:, [3, 4, 5, 9, 11, 13]] = [480., 500., 700., 8., 10., 12.]
    matrix[:, [1, 2, 15]] = [.5, 65., 2050.]
    return dict(id=f"synth-{i}", answer=float(i),
                inputs=dict(flight_f64le=base64.b64encode(matrix.tobytes()).decode(),
                            sample_count=9000+i))


def line(row):
    return json.dumps(row, separators=(",", ":")).encode()+b"\n"


def key(row):
    return sha256(row.rstrip(b"\r\n")).digest()[:16]


class FlightPrefix(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.file = Path(tmp.name)/"flight.jsonl"
        self.rows = [line(flight(i)) for i in range(4)]
        self.paths, _ = data.flatten(flight(0)["inputs"])
        self.prefix = b"".join(self.rows[:3])
        self.old = {key(row): np.array([1000.+i, 2000.+i]) for i, row in enumerate(self.rows[:3])}

    def read(self, raw, prefix=None):
        self.file.write_bytes(raw)
        state = dict(model=object(), lookup=self.old,
                     digest=data.sha256(self.prefix if prefix is None else prefix))
        with patch.object(drift, "project", side_effect=lambda model, x, *, serving=False: x[:, :2]), \
                patch.object(data, "decode_signal", wraps=data.decode_signal) as decode:
            result = data.read_dataset(self.file, "regression", [], self.paths,
                                       extend=True, projection=state)
        self.assertEqual(result["sha256"], data.sha256(raw))
        self.assertEqual(state["keys"], [key(r) for r in raw.splitlines() if r.strip()])
        self.assertEqual(decode.call_count, len(result["ids"])-result["cache_hits"])
        return result

    def test_exact_prefix_and_growth(self):
        with patch.object(data.hashlib, "sha256", wraps=sha256) as digest:
            result = self.read(self.prefix+self.rows[3])
        # The three old rows share a prefix check. Only the new row needs a row hash.
        self.assertEqual(sum(len(call.args[0]) == len(self.rows[3])-1
                             for call in digest.call_args_list), 1)
        self.assertEqual(result["cache_hits"], 3)
        self.assertEqual(result["ids"], [f"synth-{i}" for i in range(4)])
        np.testing.assert_array_equal(result["y"], np.arange(4))
        np.testing.assert_array_equal(result["x"][:3], list(self.old.values()))
        only = self.read(self.prefix)
        self.assertEqual(only["cache_hits"], 3)
        np.testing.assert_array_equal(only["x"], list(self.old.values()))

    def test_reorder_truncate_and_replace(self):
        a, b, c, tail = self.rows
        for raw, positions in ((b+c+a, [1, 2, 0]), (b+a, [1, 0]), (c+b+a+tail, [2, 1, 0])):
            result = self.read(raw)
            self.assertEqual(result["cache_hits"], len(positions))
            np.testing.assert_array_equal(result["x"][:len(positions)],
                                          np.array(list(self.old.values()))[positions])
        changed = self.read(a+line(dict(flight(1), answer=9.))+c)
        self.assertEqual(changed["cache_hits"], 2)
        np.testing.assert_array_equal(changed["y"], [0., 9., 2.])
        self.assertLess(changed["x"][1, 0], 1000.)

    def test_layout_and_blank_lines(self):
        source = [json.dumps(flight(i)).encode()+b"\r\n" for i in range(3)]
        self.old = {key(row): np.array([i, i+1.]) for i, row in enumerate(source)}
        prefix = b"".join(source)
        for raw in (prefix, b"\n"+prefix, prefix.rstrip(b"\r\n")):
            result = self.read(raw, prefix=raw)
            np.testing.assert_array_equal(result["x"], list(self.old.values()))

    def test_reject_invalid_new_or_replaced_row(self):
        malformed = [line(dict(flight(3), answer=x)) for x in (True, -1., float("nan"))]
        malformed += [line(dict(flight(3), id="synth-0")), line(dict(flight(3), id="")),
                      self.rows[3].replace(b'"id":', b'"id":0,"id":'),
                      self.rows[3].replace(b'"flight_f64le":"', b'"flight_f64le":"!')]
        for row in malformed:
            for prefix in (self.prefix, self.rows[0]):
                with self.assertRaises(ValueError):
                    self.read(prefix+row)


if __name__ == "__main__":
    unittest.main()
