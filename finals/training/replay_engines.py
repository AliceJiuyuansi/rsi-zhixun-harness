"""Paired engine holdouts. Only train on the other units and released training rows."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def replay(root, tmp, action, stress=0, skip=0.):
    import drift
    import signals
    from baselines.data import read_dataset
    from baselines.model import Model
    from evidence import TrainingSplit

    source = root/"C"/"public"
    path = source/"train.jsonl"
    raw = path.read_bytes().splitlines(keepends=True)
    original = read_dataset(path, "regression", [], extend=True)
    y = original["y"]
    # Only for defining folds in the public development data, never for prediction.
    folds = np.split(np.arange(len(y)), np.flatnonzero(np.diff(y) > 0)+1)
    if len(folds) != 4 or min(map(len, folds)) < 25:
        raise ValueError("expected four complete v4 training trajectories")
    config = json.loads((root/"C/baselines/configs/C.json").read_text())
    data = SimpleNamespace(train_path=tmp/"fit.jsonl", validation_path=source/"validation.jsonl")
    for index, held in enumerate(folds):
        other = np.setdiff1d(np.arange(len(y)), held)
        data.train_path.write_bytes(b"".join(raw[i] for i in other))
        x, target = original["x"][other, :18], y[other]
        settings = {k: config[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}
        parent = Model("regression", original["paths"], [], x, target, **settings)
        parent.meta["profile"] = "C"
        parent.fit(x, target, config["epochs"])
        train, val = drift.splits(parent, data, tmp)
        model = signals.fit(parent, train, signals.PLANS["C"][action])
        initial = signals.measure(model, val)
        before = signals.measure(parent, val)
        if initial["rmse"] >= before["rmse"] or not signals.guard(before, initial):
            raise ValueError("first candidate failed acceptance")
        v = drift.project(model, val["x"])
        held = held[round(len(held)*skip):]
        schedules = [(held, 0), (held[np.linspace(0, len(held)-1, 25).round().astype(int)], 0)]
        # Perturb the sampling phase and validation position without changing the fitted parent.
        for rep in range(stress):
            rng = np.random.default_rng(137+100*index+rep)
            sampled = np.array([rng.choice(group) for group in np.array_split(held, 25)])
            schedules.append((sampled, rep % 5))
        for schedule, (rows, offset) in enumerate(schedules):
            active = model
            xv, yv = v, val["y"]
            scores, adopted = [], []
            for stage, block in enumerate(np.array_split(rows, 5)):
                prediction = active.predict(original["x"][block])
                scores.append(float(np.sqrt(np.mean((prediction-y[block])**2))))
                if stage == 4:
                    break
                # Release after scoring, keeping each fifth observation for assessment.
                mask = np.arange(len(block)) % 5 == offset
                fresh, added = block[mask], block[~mask]
                def features(ids):
                    return drift.project(model, original["x"][ids])
                new = np.r_[np.zeros(len(yv), bool), np.ones(len(fresh), bool)]
                xv, yv = np.vstack((xv, features(fresh))), np.r_[yv, y[fresh]]
                check = dict(projected=True, x=xv, y=yv, new=new)
                digest = hashlib.sha256(b"".join(raw[i] for i in added)).hexdigest()
                update = TrainingSplit(projected=True, x=features(added), y=y[added],
                                       new=np.ones(len(added), bool), sha256=digest)
                trial = signals.fit(active, update, drift.ADAPT["C"][action])
                a, b = signals.measure(active, check), signals.measure(trial, check)
                if (drift.accept("C", a, b) if hasattr(drift, "accept")
                        else drift.gate(a, b) and signals.guard(a, b)):
                    active = trial
                    adopted.append(stage+1)
            yield dict(fold=index, schedule=schedule, offset=offset, count=len(rows), action=action, rmse=scores, adopted_after=adopted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("version", choices=["lora_ver7", "lora_ver8", "lab60_bgas", "lora_ver9", "lora_ver10", "lora_ver11", "lora_ver12"])
    parser.add_argument("--action", default="A7", choices=["A0", "A7"])
    parser.add_argument("--stress", type=int, default=0, help="additional jittered schedules per engine")
    parser.add_argument("--skip", type=float, default=0., choices=[0., .1, .2, .3, .4],
                        help="omit a fraction of the held trajectory before sampling")
    args = parser.parse_args()
    archive = ROOT/"dist"/(args.version+".zip")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if f"{digest}  {archive.name}" not in (ROOT/"SHA256SUMS").read_text().splitlines():
        raise ValueError("archive mismatch")
    with tempfile.TemporaryDirectory() as td:
        with ZipFile(archive) as z:
            z.extractall(td)
        sys.path.insert(0, str(Path(td)/"src"))
        for result in replay(args.data, Path(td), args.action, args.stress, args.skip):
            print(json.dumps(dict(result, sha256=digest, skip=args.skip), allow_nan=False))
