"""Compare routing policies using identical training-only starts, no accepted updates."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile
import numpy as np
from replay_transfer import ROOT


def measure(root, work):
    import drift
    import signals
    import routing
    from baselines.data import read_dataset
    from baselines.model import Model
    path = root/"C"/"public"/"train.jsonl"
    raw = path.read_bytes().splitlines(keepends=True)
    data = read_dataset(path, "regression", [], extend=True)
    x, y = data["x"], data["y"]
    cfg = json.loads((root/"C/baselines/configs/C.json").read_bytes())
    settings = {k:cfg[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}
    results = {mode: [] for mode in ("hard", "soft", "hybrid", "no_motion", "cautious")}
    original = routing.gate
    decided = []
    for held in np.split(np.arange(len(y)), np.flatnonzero(np.diff(y) > 0)+1):
        fit = np.setdiff1d(np.arange(len(y)), held)
        model = Model("regression", data["paths"], [], x[fit, :18], y[fit], **settings)
        model.meta["profile"] = "C"
        model.fit(x[fit, :18], y[fit], cfg["epochs"])
        train_path = work/"train.jsonl"
        train_path.write_bytes(b"".join(raw[i] for i in fit))
        holdout_path = work/"holdout.jsonl"
        holdout_path.write_bytes(b"".join(raw[i] for i in held))
        files = SimpleNamespace(train_path=train_path, validation_path=holdout_path)
        train, _ = drift.splits(model, files, work)
        candidate = signals.fit(model, train, signals.PLANS["C"]["A7"])
        head = candidate.meta["signal_v5"]
        query = x[held].copy()
        starts = [np.array_split(np.arange(round(skip*len(held)), len(held)), 5)[0]
                  for skip in (0., .1, .2, .3, .4)]
        for mode, rows in results.items():
            captured = []
            def track(risk, policy):
                w = original(risk, mode if mode != "no_motion" else "hybrid")
                captured.append(w)
                return w
            routing.gate = track
            head["fleet"]["mode"] = mode
            if hasattr(candidate, "_thermal_arrays"):
                del candidate._thermal_arrays
            if mode == "no_motion":
                head["fleet"]["response"]["scale"] = [1.e30]*3
            try:
                p = candidate.predict(query)
            finally:
                routing.gate = original
                if mode == "no_motion":
                    head["fleet"]["response"] = routing.fit_response(head, train)
            rows.append([float(np.mean((p[j]-y[held[j]])**2)) for j in starts])
            if mode == "hybrid":
                w, = captured
                decided.extend(np.isin(w[np.concatenate(starts)], [0., 1.]).tolist())
                np.testing.assert_allclose(p[:3], [candidate.predict(row[None])[0] for row in query[:3]],
                                           rtol=1.e-6, atol=1.e-5)
    return dict(hard_fraction=float(np.mean(decided)), modes={
        k: dict(rmse=float(np.sqrt(np.mean(v))), worst=float(np.sqrt(np.max(v))),
                devices=np.sqrt(np.mean(v, axis=1)).tolist()) for k,v in results.items()})


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("data", type=Path)
    args = cli.parse_args()
    archive = ROOT/"dist/lora_ver19.zip"
    digest = sha256(archive.read_bytes()).hexdigest()
    assert f"{digest}  {archive.name}" in (ROOT/"SHA256SUMS").read_text().splitlines()
    with TemporaryDirectory() as td:
        with ZipFile(archive) as z:
            z.extractall(td)
        sys.path.insert(0, str(Path(td)/"src"))
        print(json.dumps(dict(archive=digest, **measure(args.data, Path(td))), allow_nan=False))
