"""Check every built ZIP with public v4 rows and locally supplied starting checkpoints. No fitting."""
import argparse
import hashlib
import io
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from contest_harness.predict import serve_predictions

ROOT = Path(__file__).resolve().parent


def probe(archive, data, checkpoints, tmp):
    with ZipFile(archive) as z:
        z.extractall(tmp)
    sys.path.insert(0, str(tmp / "src"))
    from contest_submission import predict
    from baselines.data import read_dataset
    from baselines.model import Model

    for key, field in zip("ABC", ("cwru_f64le", "ims_i16le_planes", "flight_f64le")):
        directory = checkpoints / ("fit-" + key)
        model = Model.load(directory / "checkpoint.npz")
        task = model.meta["task"]
        for split in ("train", "validation"):
            path = tmp / (split + ".jsonl")
            with (data / key / "public" / path.name).open() as f:
                lines = list(itertools.islice(f, 12))
            assert len(lines) == 12 and all(field in json.loads(l)["inputs"] for l in lines)
            path.write_text("".join(lines))
            dataset = read_dataset(path, task, model.meta["classes"], model.meta["paths"])
            x = dataset["x"]
            assert np.isfinite(x).all() and len(x) == len(lines)
        inputs = (json.dumps({"task": task, "inputs": json.loads(l)["inputs"]}) + "\n" for l in lines)
        buf = io.StringIO()
        with patch("contest_harness.predict.model_dir", return_value=directory):
            serve_predictions(predict, inputs, buf)
        outputs = [json.loads(l)["outputs"] for l in buf.getvalue().splitlines()]
        if key == "A":
            assert all([s["label"] for s in row] == model.meta["classes"] for row in outputs)
            scores = [[s["score"] for s in row] for row in outputs]
        else:
            scores = [row["value"] for row in outputs]
        np.testing.assert_allclose(scores, model.predict(x), rtol=1e-10, atol=1e-10)
        assert len(set(buf.getvalue().splitlines())) > 1
        print(archive.name, key, "12 train / 12 validation, SDK output matches batch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("--dist", type=Path, default=ROOT / "dist")
    parser.add_argument("--single", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.single:
        with tempfile.TemporaryDirectory() as tmp:
            probe(args.single, args.data, args.checkpoints, Path(tmp))
    else:
        for line in (ROOT / "SHA256SUMS").read_text().splitlines():
            digest, name = line.split()
            path = args.dist / name
            assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
            subprocess.run([sys.executable, "-B", __file__, args.data, args.checkpoints,
                            "--single", path], check=True)
