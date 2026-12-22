"""Validate actual A training volume and single-waveform inference from the ZIP."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np


def verify(data, tmp):
    root = Path(__file__).resolve().parents[1]
    package = root/"dist/lora_ver48.zip"
    stamp = sha256(package.read_bytes()).hexdigest()
    assert f"{stamp}  {package.name}" in (root/"SHA256SUMS").read_text().splitlines()
    with ZipFile(package) as z:
        z.extractall(tmp)
    sys.path.insert(0, str(tmp/"src"))
    import contest_submission
    import signals
    from baselines.data import CW_SCHEMA, flatten
    from baselines.predict import predict
    assert Path(signals.__file__).is_relative_to(tmp/"src")
    parent = SimpleNamespace(meta=dict(profile="A", task="classification", paths=CW_SCHEMA,
                                       classes=["Normal", "Inner", "Ball", "Outer"]))
    files = SimpleNamespace(train_path=data/"train.jsonl", validation_path=data/"validation.jsonl")
    session = SimpleNamespace(parent=parent, meta=parent.meta, state=tmp)
    train, val = contest_submission.Session.read_splits(session, files)
    assert len(train["y"]) == 1599 and len(val["y"]) == 829
    model = signals.fit(parent, train, signals.PLANS["A"]["A0"])
    assert model.meta["signal_v5"]["orders"]["burst47"]["distinct"]
    report = dict(archive=stamp)
    for part, path, observed in (("train", files.train_path, train),
                                 ("validation", files.validation_path, val)):
        rows = [json.loads(line)["inputs"] for line in path.read_bytes().splitlines()]
        single = np.array([flatten(x, extend="burst47")[1] for x in rows])
        batch = observed["x"]
        np.testing.assert_array_equal(single[:, 6:], batch[:, 6:])
        design = signals.design(batch, "A", model.meta["signal_v5"])
        served = []
        mixer = signals.mix_orders

        def collect(x, *args, **kwargs):
            served.append(x.copy())
            return mixer(x, *args, **kwargs)

        with patch.object(signals, "mix_orders", collect):
            online = np.array([[item["score"] for item in predict(model, x)["outputs"]] for x in rows])
        np.testing.assert_array_equal(design, np.concatenate(served, axis=0))
        expected = signals.predict_head(model.meta, batch)
        np.testing.assert_allclose(online, expected, rtol=0., atol=1.e-12)
        np.testing.assert_array_equal(online.argmax(1), expected.argmax(1))
        report[part] = dict(n=len(rows), max_delta=float(np.max(abs(online-expected))),
                            errors=int(np.sum(online.argmax(1) != observed["y"])))
    return report


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path, help="v4 A/public directory")
    with TemporaryDirectory() as tmp:
        print(json.dumps(verify(cli.parse_args().data, Path(tmp)), indent=2, allow_nan=False))
