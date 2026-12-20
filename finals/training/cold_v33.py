"""Paired C cold-start evaluation of two packaged A1 models, without model calls.

Build lora_ver32 and lora_ver33 first. Pass the v4 data directory. All reported
predictions use single-flight requests through the SDK, including distillation.
"""
import argparse
from hashlib import sha256
import io
import json
from math import comb
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np


VERSIONS = ("lora_ver32", "lora_ver33")


def digest(data):
    return sha256(data).hexdigest()


def weights(n):
    """Weights for the first five sorted positions out of 25 sampled flights."""
    # A flight at index i is selected with k earlier flights for k in [0,4].
    # Count all choices of the k earlier and 24-k later flights. Divide by
    # five slots per sample. This integrates squared error, not RMSE.
    uniform = np.array([sum(comb(i, k)*comb(n-i-1, 24-k) for k in range(5))
                        for i in range(n)], dtype=float)/(5*comb(n, 25))
    eye = np.eye(n)
    result = {"sparse": eye[np.linspace(0, n-1, 25).round().astype(int)[:5]].mean(0),
              "uniform": uniform}
    for key, start in (("early", 0), ("middle", (n-25)//2), ("late", n-25)):
        result[key] = eye[start:start+5].mean(0)
    for w in result.values():
        np.testing.assert_allclose(w.sum(), 1., atol=1.e-12, rtol=0.)
    return result


def serve(checkpoint, rows):
    from contest_harness.predict import serve_predictions
    from contest_submission import predict

    requests = (json.dumps(dict(task="regression", inputs=r["inputs"]))+"\n" for r in rows)
    out = io.StringIO()
    with patch("contest_harness.predict.model_dir", return_value=checkpoint.parent):
        serve_predictions(predict, requests, out)
    pred = np.asarray([json.loads(line)["outputs"]["value"]
                       for line in out.getvalue().splitlines()])
    if pred.shape != (len(rows),) or not np.isfinite(pred).all() or (pred < 0.).any():
        raise ValueError("invalid packaged prediction")
    return pred


def run(root, data, folder, version, flight=False):
    archive = root/"dist"/(version+".zip")
    stamp = digest(archive.read_bytes())
    if f"{stamp}  {archive.name}" not in (root/"SHA256SUMS").read_text().splitlines():
        raise ValueError("unverified archive")
    with ZipFile(archive) as package:
        package.extractall(folder)
    sys.path.insert(0, str(folder/"src"))
    from baselines.data import read_dataset
    from baselines.model import Model
    import decision
    import device_state as state
    from evidence import TrainingSplit
    import signals

    if decision.VERSION != version:
        raise ValueError("wrong release")
    cfg = json.loads((data/"C/baselines/configs/C.json").read_bytes())
    settings = {k: cfg[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}
    path = data/"C/public/train.jsonl"
    validation = path.with_name("validation.jsonl")
    lines = path.read_bytes().splitlines(keepends=True)
    rows = [json.loads(line) for line in lines]
    valid_rows = [json.loads(line) for line in validation.read_bytes().splitlines()]
    original = read_dataset(path, "regression", [])
    audit = read_dataset(validation, "regression", [], extend=True)
    if set(original["ids"]).intersection(audit["ids"]):
        raise ValueError("public splits overlap")
    units = state.sections(original["y"])
    if len(units) != 4 or min(map(len, units)) < 25:
        raise ValueError("need four complete training engines")
    pairs, errors, full = [], [], None
    for i in range(len(units)+1):
        work = folder/f"fit-{i}"
        work.mkdir()
        source = work/"source.jsonl"
        source.write_bytes(b"".join(lines[j] for k, group in enumerate(units) if k != i for j in group))
        stats = {}
        train = TrainingSplit(read_dataset(source, "regression", [], extend=True, stats=stats),
                              condition=stats)
        x, y = train["x"][:, :18], train["y"]
        base = Model("regression", train["paths"], [], x, y, **settings)
        base.meta["profile"] = "C"
        base.fit(x, y, cfg["epochs"])
        initial = work/"parent.npz"
        base.save(initial)
        child = state.fit(base, train, state.COLD36["A13"] if flight else state.INITIAL["A1"])
        before = signals.measure(base, audit)
        after = signals.measure(child, audit)
        if after["rmse"] >= before["rmse"] or not signals.guard(before, after):
            raise ValueError(f"Cold start failed the initial acceptance guard in fold {i}")
        checkpoint = work/"model"/"model.npz"
        checkpoint.parent.mkdir()
        child.save(checkpoint)
        queries = [rows[k] for k in units[i]] if i < len(units) else valid_rows
        pred = serve(checkpoint, queries)
        err = pred-np.array([r["answer"] for r in queries])
        pairs.append(dict(train=train["sha256"], initial=digest(initial.read_bytes()),
                          rows=len(err)))
        if i == len(units):
            full = dict(n=len(err), rmse=float(np.sqrt(np.mean(err**2))),
                        bias=float(err.mean()), guard_rmse=float(after["rmse"]))
        else:
            errors.append({key: dict(mse=float(w @ (err**2)), bias=float(w @ err))
                           for key, w in weights(len(err)).items()})
    results = {}
    for key in errors[0]:
        mse = np.array([fold[key]["mse"] for fold in errors])
        results[key] = dict(rmse=float(np.sqrt(mse.mean())),
                            per_engine=np.sqrt(mse).tolist(), worst=float(np.sqrt(mse.max())),
                            bias=float(np.mean([fold[key]["bias"] for fold in errors])))
    return dict(archive=stamp, paired=pairs, first=results, validation=full)


def compare(args, versions=VERSIONS):
    output = {}
    for version in versions:
        cmd = [sys.executable, "-B", __file__, args.data, "--root", args.root, "--worker", version]
        if args.flight37:
            cmd.append("--flight37")
        output[version] = json.loads(subprocess.check_output(cmd))
    a, b = [output[v] for v in versions]
    if a["paired"] != b["paired"]:
        raise ValueError("unmatched source split or initial checkpoints")
    return output


if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="directory containing dist and SHA256SUMS")
    pair = ("lora_ver36", "lora_ver37")
    parser.add_argument("--flight37", action="store_true", help="compare A13 with and without single-flight routing")
    parser.add_argument("--worker", choices=(*VERSIONS, *pair), help=argparse.SUPPRESS)
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        versions = pair if args.flight37 else VERSIONS
        report = (run(args.root, args.data, Path(tmp), args.worker, args.flight37)
                  if args.worker else compare(args, versions))
        print(json.dumps(report, indent=2, allow_nan=False))
