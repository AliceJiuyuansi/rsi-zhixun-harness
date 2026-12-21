"""C A12 vs directional response on training engines held out one at a time.

Use the v4 root containing C/. Keep the cold model frozen for the entire
trajectory. Stage weights integrate uniformly sampling 25 records without
replacement and sorting them in trajectory order. This is a development
diagnostic, not a simulation of updates or official scores.
"""
from argparse import ArgumentParser
import json
from math import comb
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from baselines.data import read_dataset
from baselines.model import Model
import device_state
import drift
from evidence import TrainingSplit
import response_v38


def windows(n):
    if n < 25:
        raise ValueError("fewer than 25 flights in held engine")
    out = {}
    for stage in range(5):
        slots = range(5*stage, 5*stage+5)
        out[f"S{stage+1}"] = np.array([
            sum(comb(i, k)*comb(n-i-1, 24-k) for k in slots) for i in range(n)
        ], dtype=float)/(5*comb(n, 25))
    out["all"] = np.full(n, 1./n)
    out["first_five"] = np.eye(n)[:5].mean(0)
    out["sparse_S1"] = np.eye(n)[np.linspace(0, n-1, 25).round().astype(int)[:5]].mean(0)
    for w in out.values():
        np.testing.assert_allclose(w.sum(), 1., rtol=0., atol=1.e-12)
    return out


def summarize(error, win):
    return {key: dict(rmse=float(np.sqrt(w@(error**2))), bias=float(w@error))
            for key, w in win.items()}


def evaluate(root, folder):
    cfg = json.loads((root/"C/baselines/configs/C.json").read_bytes())
    params = {k: cfg[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}
    src = root/"C/public/train.jsonl"
    rows = src.read_bytes().splitlines(keepends=True)
    full = read_dataset(src, "regression", [], extend=True)
    result = []
    for i, held in enumerate(device_state.sections(full["y"])):
        path = folder/"visible.jsonl"
        ids = np.setdiff1d(np.arange(len(rows)), held)
        path.write_bytes(b"".join(rows[k] for k in ids))
        stats = {}
        train = TrainingSplit(read_dataset(path, "regression", [], extend=True, stats=stats),
                              condition=stats)
        if set(train["ids"]).intersection(full["ids"][k] for k in held):
            raise ValueError("training and held engine overlap")
        x, y = train["x"][:, :18], train["y"]
        parent = Model("regression", train["paths"], [], x, y, **params)
        parent.meta["profile"] = "C"
        parent.fit(x, y, cfg["epochs"])
        model = device_state.fit(parent, train, device_state.COLD35["A12"])
        h = model.meta["signal_v5"]
        features, truth = full["x"][held], full["y"][held]
        p = drift.project(model, features, serving=True)
        if p.shape != (len(held), 19):
            raise ValueError("benchmark requires the unmodified A12 reference")
        base = device_state.predict(h, p)
        groups = device_state.sections(train["y"])
        clock = dict(h, response38=response_v38.fit(h, train, groups))
        absolute = response_v38.project(clock, features, p)
        pred = response_v38.cold(clock, np.column_stack((p, absolute)), base)
        win = windows(len(held))
        methods = {"reference": base, "absolute_cold_only": absolute[:, 0], "deployed": pred}
        reports = {key: summarize(out-truth, win) for key, out in methods.items()}
        result.append(dict(fold=i, n=len(held), active=int((abs(pred-base) > 1.e-8).sum()),
                           metrics=reports))
    summary = {name: {key: float(np.sqrt(np.mean([
        fold["metrics"][name][key]["rmse"]**2 for fold in result
    ]))) for key in win} for name in methods}
    return dict(equal_engine_rmse=summary, folds=result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    with TemporaryDirectory() as tmp:
        print(json.dumps(evaluate(parser.parse_args().data, Path(tmp)), indent=2, allow_nan=False))
