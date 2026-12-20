"""Paired first-release readout ablation using only public training devices.

Run with Python 3.11 and NumPy from finals:
python training/renew_v35.py /path/to/v4 output.json --cold A1 --action A11
"""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from renew_search_v34 import (Model, TrainingSplit, distill_v32, drift, plans, read_dataset,
                              release, signals, state)


def stream(seed, data, ids, action, enabled):
    train_x, query_x, y, audit_x, audit_y = data
    checks, seen, errors = [], [], []
    parent = seed
    active = 0
    blocks = ids.reshape(5, 5)
    for batch, target in zip(blocks, blocks[1:]):
        checks.append(batch[0])
        seen.extend(batch[1:])
        t, v = release(train_x, query_x, y, audit_x, audit_y, checks, seen)
        before = drift.measure(parent, v)
        child = state.fit(parent, t, state.ADAPT[action])
        if not enabled:
            child.meta["signal_v5"].get("renewal", {}).pop("continuation", None)
        _, review = drift.select_update("C", parent, child, t, before, v)
        if review["passed"] and review["validation"]:
            parent = child
            seen.clear()
            active += int(review.get("continuation", False))
        p = query_x[target]
        h = parent.meta["signal_v5"]
        pred = state.predict(h, p)
        scalar = np.array([state.predict(h, x[None])[0] for x in p])
        np.testing.assert_allclose(scalar, pred, atol=1.e-9, rtol=0.)
        errors.append(float(np.mean((pred-y[target])**2)))
    return errors, active


def run(args, tmp):
    root = args.data/"C"
    config = json.loads((root/"baselines/configs/C.json").read_text())
    settings = {k: config[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}
    src = root/"public/train.jsonl"
    data = read_dataset(src, "regression", [], extend=True)
    audit = read_dataset(src.with_name("validation.jsonl"), "regression", [], extend=True)
    if set(data["ids"]).intersection(audit["ids"]):
        raise ValueError("training and validation overlap")
    raw = src.read_bytes().splitlines(keepends=True)
    groups = state.sections(data["y"])
    rows = []
    for i, unit in enumerate(groups):
        path = tmp/"fit.jsonl"
        path.write_bytes(b"".join(raw[j] for k, g in enumerate(groups) if i != k for j in g))
        stats = {}
        t = TrainingSplit(read_dataset(path, "regression", [], extend=True, stats=stats), condition=stats)
        x = t["x"][:, :18]
        base = Model("regression", t["paths"], [], x, t["y"], **settings)
        base.meta["profile"] = "C"
        base.fit(x, t["y"], config["epochs"])
        seed = state.fit(base, t, state.COLD35[args.cold])
        before, after = signals.measure(base, audit), signals.measure(seed, audit)
        if after["rmse"] >= before["rmse"] or not signals.guard(before, after):
            raise ValueError(f"cold model rejected in fold {i}")
        x, y = data["x"][unit], data["y"][unit]
        projection = (state.project(seed, x), distill_v32.validation(seed, x), y,
                      distill_v32.validation(seed, audit["x"]), audit["y"])
        for mode, idx in plans(len(y), i, args.seeds):
            control, _ = stream(seed, projection, idx, args.action, False)
            trial, active = stream(seed, projection, idx, args.action, True)
            rows.append(dict(fold=i, plan=mode, control=control, trial=trial, active=active))
    summary = {}
    for group in ("fixed", "random"):
        sub = [r for r in rows if r["plan"].isdigit() == (group == "random")]
        if not sub:
            continue
        summary[group] = dict(count=len(sub), adopted=sum(r["active"] for r in sub))
        for variant in ("control", "trial"):
            mse = np.array([r[variant] for r in sub]).reshape(len(groups), -1, 4)
            summary[group][variant] = dict(stages=np.sqrt(mse.mean((0, 1))).tolist(),
                                          worst=float(np.sqrt(mse.max())),
                                          pooled=float(np.sqrt(mse.mean())),
                                          s2_by_device=np.sqrt(mse[:, :, 0].mean(1)).tolist())
    return dict(cold=args.cold, action=args.action, seeds=list(args.seeds), summary=summary, mse=rows)


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cold", choices=tuple(state.COLD35), default="A1")
    parser.add_argument("--action", choices=("A9", "A10", "A11"), default="A11")
    parser.add_argument("--seeds", type=int, nargs="+", default=tuple(range(3533, 3557)))
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        report = run(args, Path(folder))
    with args.output.open("x") as output:
        json.dump(report, output, allow_nan=False)
        output.write("\n")
    print(json.dumps(report["summary"], allow_nan=False))
