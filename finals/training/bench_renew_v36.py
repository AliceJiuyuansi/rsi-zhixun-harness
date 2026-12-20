"""C release ablation. Use only the v4 public training fleet as test devices.

From finals run python training/bench_renew_v36.py /path/to/data output.json
The first-step four-way diagnostic holds the fitted clock fixed. Separately,
the deployable alternatives are recursively evaluated through the last stage.
"""
from argparse import ArgumentParser
from copy import deepcopy
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from renew_search_v34 import (Model, TrainingSplit, distill_v32, drift, plans,
                              read_dataset, release, signals, state)
import renew_v34 as previous
import renew_v36 as arrival

ARMS = ("base", "local", "arrival", "both")
ACTIONS = {"carry": state.ADAPT["A1"], "ver35": state.ADAPT["A9"],
           "ver36": arrival.SPECS["A14"]}


def four_way(parent, train, val, block, labels):
    """Inspect independent readouts without loosening the clock gate."""
    child = state.fit(parent, train, ACTIONS["carry"])
    before = drift.measure(parent, val)
    measured, verdict = drift.select_update("C", parent, child, train, before, val)
    if not (verdict["passed"] and verdict["validation"]):
        return dict(reason=verdict["reason"])
    points = np.vstack((block, val["x"]))
    h = child.meta["signal_v5"]
    base = state.predict(h, points)
    legacy = deepcopy(child)
    previous.prepare(parent, legacy, train, state.ADAPT["A9"])
    local = previous.predict(legacy.meta["signal_v5"], points, base)
    arrival.prepare(parent, child, train, ACTIONS["ver36"])
    info = h.get("renewal")
    if not info:
        return dict(reason="unsupported")
    single = arrival.predict(h, points, base)
    both = arrival.predict(h, points, local)
    limits = arrival.limits(measured, info)
    rows = {}
    for key, candidate in zip(ARMS, (base, local, single, both), strict=True):
        result = drift.score_projection(h, val, candidate[len(labels):])
        rejected = [k for k, cap in limits.items() if result[k] > cap+1.e-8]
        deploy = candidate[:len(labels)]
        rows[key] = dict(metrics={k: result[k] for k in limits},
                         rejected=rejected, mse=float(np.mean((deploy-labels)**2)),
                         changed=int(np.sum(abs(deploy-base[:len(labels)]) > 1.e-7)))
    return dict(reason="paired", limits=limits, arms=rows)


def stream(seed, projection, ids):
    tp, sp, y, vp, vy = projection
    blocks = ids.reshape(5, 5)
    train, val = release(tp, sp, y, vp, vy, [ids[0]], ids[1:5])
    diagnostic = four_way(seed, train, val, sp[blocks[1]], y[blocks[1]])
    results = {}
    for arm, action in ACTIONS.items():
        parent = seed
        seen, checks, errors = [], [], []
        first = None
        for step, (batch, target) in enumerate(zip(blocks[:-1], blocks[1:], strict=True)):
            checks.append(batch[0])
            seen.extend(batch[1:])
            t, v = release(tp, sp, y, vp, vy, checks, seen)
            before = drift.measure(parent, v)
            child = state.fit(parent, t, action if not step else ACTIONS["ver35"])
            after, verdict = drift.select_update("C", parent, child, t, before, v)
            if verdict["passed"] and verdict["validation"]:
                parent = child
                seen.clear()
                check = drift.measure(child, v)
                np.testing.assert_allclose(check["rmse"], after["rmse"], atol=1.e-9, rtol=0.)
            if not step:
                first = verdict
            h = parent.meta["signal_v5"]
            pred = state.predict(h, sp[target])
            single = np.array([state.predict(h, row[None])[0] for row in sp[target]])
            np.testing.assert_allclose(pred, single, atol=1.e-9, rtol=0.)
            errors.append(float(np.mean((pred-y[target])**2)))
        results[arm] = dict(mse=errors, first=first)
    return dict(diagnostic=diagnostic, streams=results)


def fold(seed, projection, device, seeds):
    rows = []
    for mode, ids in plans(len(projection[2]), device, seeds):
        rows.append(dict(device=device, mode=mode, **stream(seed, projection, ids)))
    return rows


def summary(rows):
    table = {}
    for kind in ("fixed", "random"):
        group = [r for r in rows if r["mode"].isdigit() == (kind == "random")]
        if not group:
            continue
        paired = [r["diagnostic"]["arms"] for r in group if r["diagnostic"]["reason"] == "paired"]
        report = dict(count=len(group), paired=len(paired), diagnostic={}, streams={})
        if paired:
            for arm in ARMS:
                raw = np.array([r[arm]["mse"] for r in paired])
                report["diagnostic"][arm] = dict(
                    s2=float(np.sqrt(raw.mean())), worst=float(np.sqrt(raw.max())),
                    within_bounds=sum(not r[arm]["rejected"] for r in paired),
                    changed=sum(r[arm]["changed"] for r in paired))
        for arm in ACTIONS:
            mse = np.array([r["streams"][arm]["mse"] for r in group])
            devices = np.array([r["device"] for r in group])
            old = np.array([r["streams"]["ver35"]["mse"][0] for r in group])
            report["streams"][arm] = dict(
                stages=np.sqrt(mse.mean(0)).tolist(), worst=float(np.sqrt(mse.max())),
                pooled=float(np.sqrt(mse.mean())),
                s2_by_device=[float(np.sqrt(mse[devices == i, 0].mean())) for i in np.unique(devices)],
                better=int(np.sum(mse[:, 0] < old-1.e-8)), worse=int(np.sum(mse[:, 0] > old+1.e-8)))
        table[kind] = report
    return table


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
        if args.device is not None and args.device != i:
            continue
        path = tmp/"fit.jsonl"
        path.write_bytes(b"".join(raw[j] for k, g in enumerate(groups) if i != k for j in g))
        stats = {}
        t = TrainingSplit(read_dataset(path, "regression", [], extend=True, stats=stats), condition=stats)
        x = t["x"][:, :18]
        base = Model("regression", t["paths"], [], x, t["y"], **settings)
        base.meta["profile"] = "C"
        base.fit(x, t["y"], config["epochs"])
        seed = state.fit(base, t, state.COLD36[args.cold])
        before, after = signals.measure(base, audit), signals.measure(seed, audit)
        if after["rmse"] >= before["rmse"] or not signals.guard(before, after):
            raise ValueError(f"cold model rejected in fold {i}")
        x, y = data["x"][unit], data["y"][unit]
        projection = (state.project(seed, x), distill_v32.validation(seed, x), y,
                      distill_v32.validation(seed, audit["x"]), audit["y"])
        rows.extend(fold(seed, projection, i, args.seeds))
    if not rows:
        raise ValueError("no devices selected")
    return dict(cold=args.cold, seeds=list(args.seeds), summary=summary(rows), rows=rows)


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", type=int)
    parser.add_argument("--cold", choices=tuple(state.COLD36), default="A1")
    parser.add_argument("--seeds", type=int, nargs="+", default=tuple(range(41191, 41271)))
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        report = run(args, Path(folder))
    with args.output.open("x") as output:
        json.dump(report, output, allow_nan=False)
        output.write("\n")
    print(json.dumps(report["summary"], allow_nan=False))
