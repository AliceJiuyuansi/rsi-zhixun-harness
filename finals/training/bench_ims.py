"""Repeat cold fit and streaming IMS inference in isolated release processes."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import process_time
from zipfile import ZipFile
import numpy as np

from replay_transfer import ROOT


def run(args, folder):
    archive = ROOT/"dist"/f"lora_ver{args.version}.zip"
    digest = sha256(archive.read_bytes()).hexdigest()
    assert f"{digest}  {archive.name}" in (ROOT/"SHA256SUMS").read_text().splitlines()
    with ZipFile(archive) as z:
        z.extractall(folder)
    sys.path.insert(0, str(folder/"src"))
    from baselines.data import read_dataset, json_value
    from baselines.model import Model
    from baselines.predict import predict
    from evidence import TrainingSplit
    import signals
    import drift
    data = args.data/"B"/"public"
    initial = Model.load(args.checkpoints/"fit-B"/"checkpoint.npz")
    train, valid = data/"train.jsonl", data/"validation.jsonl"
    start = process_time()
    fit = TrainingSplit(read_dataset(train, "regression", [], extend=True))
    loading = process_time()-start
    start = process_time()
    model = signals.fit(initial, fit, signals.PLANS["B"]["A2"])
    fitting = process_time()-start
    check = read_dataset(valid, "regression", [], extend=True)
    records = [json_value(line)["inputs"] for line in valid.read_bytes().splitlines()]
    # Compare uncorrected and locally calibrated predictions. The second fit is
    # solely for numerical equivalence. Neither model uses validation labels.
    t = TrainingSplit(projected=True, x=drift.project(model, fit["x"][-60:]), y=fit["y"][-60:],
                      new=np.ones(60, bool), sha256="equivalence")
    calibrated = signals.fit(model, t, drift.ADAPT["B"]["A2"])
    for m in (model, calibrated):
        batch = m.predict(check["x"])
        if args.entry:
            from types import SimpleNamespace
            import contest_submission
            root = Path(folder)/("updated" if m is calibrated else "initial")
            root.mkdir()
            m.save(root/"checkpoint.npz")
            context = {"artifact": {"checkpoint_paths": ["checkpoint.npz"]}}
            samples = [SimpleNamespace(task="regression", inputs=r, context=context) for r in records]
            start = process_time()
            result = np.array([contest_submission.predict(sample, root)["value"] for sample in samples])
        else:
            start = process_time()
            result = np.array([predict(m, r)["outputs"]["value"] for r in records])
        dt = process_time()-start
        assert np.isfinite(result).all() and (result >= 0.).all()
        np.testing.assert_allclose(result, batch, rtol=1.e-10, atol=1.e-8)
        print(json.dumps(dict(version=args.version, entry=args.entry, sha256=digest, load=loading, fit=fitting,
                              updated=m is calibrated, n=len(records), single=dt,
                              max_error=float(abs(result-batch).max()),
                              batch_sha256=sha256(batch.tobytes()).hexdigest())), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--entry", action="store_true", help="include checkpoint lookup and adapter")
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("version", type=int)
    with TemporaryDirectory() as tmp:
        run(parser.parse_args(), Path(tmp))
