"""Vibration gain stress test, with validation used exclusively for scoring."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def replay(data, version):
    from baselines.data import decode_signal, read_dataset, signal_features
    from baselines.model import Model
    from evidence import TrainingSplit
    import signals

    cfg = json.loads((data/"A/baselines/configs/A.json").read_bytes())
    source = data/"A/public"
    labels = ["Normal", "Inner", "Ball", "Outer"]
    train, val = [read_dataset(source/(name+".jsonl"), "classification", labels, extend=True)
                  for name in ("train", "validation")]
    if not set(train["ids"]).isdisjoint(val["ids"]):
        raise ValueError("overlap")
    x, y = train["x"][:, :6], train["y"]
    settings = {k: cfg[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}
    parent = Model("classification", train["paths"], labels, x, y, **settings)
    parent.meta["profile"] = "A"
    parent.fit(x, y, cfg["epochs"])
    models = {k: signals.fit(parent, TrainingSplit(train), spec)
              for k, spec in signals.PLANS["A"].items()}
    inputs = [json.loads(line)["inputs"] for line in (source/"validation.jsonl").read_bytes().splitlines()]
    for gain in (1., .5, 1.5, 2., 4.):
        rows = []
        for row in inputs:
            signal = gain*decode_signal(row)
            basic = signal_features(row, signal)
            rows.append(np.r_[[basic[k] for k in sorted(basic)], signals.features(signal, None)])
        features = np.array(rows)
        if gain == 1:
            np.testing.assert_allclose(features, val["x"])
        scores = {k: signals.measure(m, dict(val, x=features))["macro_f1"] for k, m in models.items()}
        print(json.dumps(dict(version=version, gain=gain, macro_f1=scores), allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("version", choices=["lab60_bgas", "lora_ver9"])
    args = parser.parse_args()
    archive = ROOT/"dist"/(args.version+".zip")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if f"{digest}  {archive.name}" not in (ROOT/"SHA256SUMS").read_text().splitlines():
        raise ValueError("archive mismatch")
    with tempfile.TemporaryDirectory() as td:
        with ZipFile(archive) as z:
            z.extractall(td)
        sys.path.insert(0, str(Path(td)/"src"))
        replay(args.data, args.version)
