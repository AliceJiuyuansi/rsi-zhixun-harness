"""Rebuild matched C starters and run two deployed cold policies on held engines.

Run with the official v4 SDK and the path containing C/. This is a paired
cold-start diagnostic only. It never calls a sampler and saves no weights.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import process_time

import numpy as np

from cold_v33 import serve, weights

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from baselines.data import read_dataset
from baselines.model import Model
from evidence import TrainingSplit
import device_state as state
import drift
import signals

SEEDS = (32117, 32147, 32189, 741803, 1269971, 5689223, 5100347, 7200593, 9300679)
METHODS = {"lifetime": "A1", "scale": "A12"}


def aggregate(errors):
    out = {}
    for name in weights(len(errors[0])):
        mse = [float(weights(len(e))[name] @ (e*e)) for e in errors]
        out[name] = dict(rmse=float(np.sqrt(np.mean(mse))), device=np.sqrt(mse).tolist())
    for name, seeds in (("paired", SEEDS), ("extra", range(35000, 35100))):
        scores = []
        for i, err in enumerate(errors):
            row = []
            for seed in seeds:
                draw = np.random.default_rng([seed, i]).choice(len(err), 25, replace=False)
                row.append(np.mean(err[np.sort(draw)[:5]]**2))
            scores.append(row)
        out[name] = dict(rmse=float(np.sqrt(np.mean(scores))), worst=float(np.sqrt(np.max(scores))),
                         device=np.sqrt(np.mean(scores, 1)).tolist(), windows=int(np.size(scores)))
    return out


def evaluate(root, tmp):
    cfg = json.loads((root/"C/baselines/configs/C.json").read_bytes())
    settings = {k: cfg[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}
    raw = (root/"C/public/train.jsonl").read_bytes().splitlines(keepends=True)
    rows = [json.loads(l) for l in raw]
    groups = state.sections(np.asarray([r["answer"] for r in rows]))
    if len(groups) != 4 or min(map(len, groups)) < 25:
        raise ValueError("expected four training engines")
    audit = root/"C/public/validation.jsonl"
    val = read_dataset(audit, "regression", [], extend=True)
    records = {k: [] for k in METHODS}
    result = {k: dict(cpu=[], sizes=[], validation=[], max_difference=0.) for k in METHODS}
    for i in range(len(groups)+1):
        source = tmp/f"fit-{i}.jsonl"
        source.write_bytes(b"".join(raw[j] for k, g in enumerate(groups) if k != i for j in g))
        stats = {}
        train = TrainingSplit(read_dataset(source, "regression", [], extend=True, stats=stats), condition=stats)
        if set(train["ids"]).intersection(val["ids"]):
            raise ValueError("public splits overlap")
        x, y = train["x"][:, :18], train["y"]
        parent = Model("regression", train["paths"], [], x, y, **settings)
        parent.meta["profile"] = "C"
        parent.fit(x, y, cfg["epochs"])
        before = signals.measure(parent, val)
        queries = [rows[j] for j in groups[i]] if i < len(groups) else [json.loads(l) for l in audit.read_bytes().splitlines()]
        for name, key in METHODS.items():
            out = result[name]
            model = state.fit(parent, train, state.COLD35[key])
            score = signals.measure(model, val)
            if score["rmse"] >= before["rmse"] or not signals.guard(before, score):
                raise ValueError(f"initial acceptance guard rejected {name} fold {i}")
            out["validation"].append(score["rmse"])
            checkpoint = tmp/f"fold-{i}-{key}"/"model.npz"
            checkpoint.parent.mkdir()
            model.save(checkpoint)
            out["sizes"].append(checkpoint.stat().st_size)
            start = process_time()
            estimate = serve(checkpoint, queries)
            out["cpu"].append(process_time()-start)
            error = estimate-np.array([r["answer"] for r in queries])
            if i == len(groups):
                prediction = drift.corrected(model.meta, drift.project(model, val["x"], serving=True))
                delta = float(np.max(np.abs(prediction-estimate)))
                np.testing.assert_allclose(prediction, estimate, rtol=0., atol=1.e-8)
                out["max_difference"] = delta
                np.testing.assert_allclose(np.sqrt(np.mean(error**2)), score["rmse"], atol=1.e-8, rtol=0.)
            else:
                records[name].append(error)
    for name in METHODS:
        result[name].update(aggregate(records[name]))
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    with TemporaryDirectory() as folder:
        print(json.dumps(evaluate(parser.parse_args().data, Path(folder)), indent=2, allow_nan=False))
