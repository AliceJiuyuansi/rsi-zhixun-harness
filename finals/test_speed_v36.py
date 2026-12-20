"""Check exact CWRU batch/scalar and IMS scratch behavior against the v4 formulas."""
import base64
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zlib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/"src"))
from baselines.data import CW_SCHEMA, decode_signal, flatten, read_dataset, sha256
from baselines.model import Model
from baselines.predict import predict
from evidence import TrainingSplit
import signals


def cwru(x):
    return {"cwru_f64le": base64.b64encode(np.asarray(x, dtype="<f8").tobytes()).decode()}


class Vibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(36)
        cls.labels = ["Normal", "Outer", "Inner", "Ball"]
        x = rng.standard_normal((39, 1024))
        x[0] = 0.
        x[0, -1] = 1.
        cls.rows = [dict(answer=cls.labels[i % 4], id=str(i), inputs=cwru(wave))
                    for i, wave in enumerate(x)]
        cls.reference = np.asarray([flatten(r["inputs"], extend=True)[1] for r in cls.rows])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)/"samples.jsonl"

    def read(self):
        return read_dataset(self.data, "classification", self.labels, CW_SCHEMA, extend=True)

    def test_tiles_and_unmapped_fallback(self):
        lines = [json.dumps(row, separators=(",", ":") if i % 4 else None).encode()
                 for i, row in enumerate(self.rows)]
        lines[3] = lines[3].replace(b"/", b"\\/")
        raw = b"\n".join([b"  ", b"\r\n".join(lines)])
        self.data.write_bytes(raw)
        tiled = self.read()
        with patch("mmap.mmap", side_effect=OSError("mapping unavailable")):
            buffered = self.read()
        for result in (tiled, buffered):
            self.assertEqual(result["sha256"], sha256(raw))
            self.assertEqual(result["ids"], [row["id"] for row in self.rows])
            np.testing.assert_array_equal(result["y"], np.arange(len(self.rows)) % 4)
            np.testing.assert_array_equal(result["x"].view("uint64"), self.reference.view("uint64"))

    def test_exact_scalar_classifier(self):
        x, y = self.reference[:-7], np.arange(len(self.rows)-7) % 4
        starter = Model("classification", CW_SCHEMA, self.labels, x[:, :6], y)
        starter.meta["profile"] = "A"
        train = TrainingSplit(x=x, y=y, sha256="train")
        for spec in signals.PLANS["A"].values():
            model = signals.fit(starter, train, spec)
            for row, values in zip(self.rows, self.reference, strict=True):
                expected = model.predict(values[None, :])[0]
                got = predict(model, row["inputs"])["outputs"]
                self.assertEqual([item["label"] for item in got], self.labels)
                self.assertEqual([item["score"] for item in got], expected.tolist())
            for obj in [cwru(np.zeros(1024)), cwru(np.full(1024, np.inf)), cwru([.8]), {}]:
                with self.assertRaises(ValueError):
                    predict(model, obj)

    def test_invalid_rows_keep_original_error(self):
        row = self.rows[0]
        raw = json.dumps(row, separators=(",", ":")).encode()
        for malformed in (b"", raw+b"\n"+raw, raw.replace(b"Normal", b"fake"),
                          raw.replace(b'"cwru_f64le":"', b'"cwru_f64le":"!'),
                          raw.replace(b'"inputs":{', b'"inputs":{"extra":0,'),
                          json.dumps(dict(row, inputs=cwru(np.zeros(1024)))).encode()):
            self.data.write_bytes(malformed)
            with self.assertRaises(ValueError):
                self.read()

    def test_ims_bit_planes(self):
        rng = np.random.default_rng(36)
        data = rng.integers(-32768, 32768, (3, 20480), dtype="<i2")
        data[:, :5] = [-32768, -1, 0, 1, 32767]
        tile = np.empty((len(data), 20480), dtype=np.float64)
        for slot, signal in zip(tile, data, strict=True):
            payload = signal.view(np.uint8).reshape(-1, 2).T.tobytes()
            inputs = dict(ims_i16le_planes=base64.b64encode(zlib.compress(payload)).decode(),
                          rms_recent=.55, rms_relative=.4)
            self.assertIs(decode_signal(inputs, ims_out=slot), slot)
            np.testing.assert_array_equal(slot.view("uint64"), (signal/1000.).view("uint64"))
            np.testing.assert_array_equal(slot.view("uint64"), decode_signal(inputs).view("uint64"))


if __name__ == "__main__":
    unittest.main()
