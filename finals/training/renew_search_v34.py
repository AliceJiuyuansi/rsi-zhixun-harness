"""C update parameter grid, paired one-step controls and independent rollouts.

All subjects come from the public training file. The validation file is
used only for model selection. No model service or online score is used.
"""
from argparse import ArgumentParser
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
import device_state as state
import distill_v32
import drift
from baselines.data import read_dataset
from baselines.model import Model
from evidence import TrainingSplit
import renew_v34 as renew
import signals

SEEDS = (32117, 32147, 32189, 741803, 1269971, 5689223)
GRID = np.array(list(product((0., .1, .2, .3, .4, .5, .65, .8, 1.),
                             (.5, 1., 1.5, 2., 2.5, 3., 3.5, 4., 4.5),
                             (0., .25, .5, .75, 1., 1.25, 1.5),
                             (.25, 1., 4., 16.))))


def plans(n, engine, seeds):
    yield "sparse", np.linspace(0, n-1, 25).round().astype(int)
    for key, index in (("early", 0), ("middle", (n-25)//2), ("late", n-25)):
        yield key, np.arange(index, index+25)
    for seed in seeds:
        rng = np.random.default_rng(np.random.SeedSequence([seed, engine]))
        yield str(seed), np.sort(rng.choice(n, 25, replace=False))


def score_grid(c, train, val, queries, labels, shadow, recovered):
    """Vectorise only temporary readouts of the same approved durable fit."""
    h = c.meta["signal_v5"]
    head = h.copy()
    head.pop("renewal", None)
    p = np.vstack((queries, val["x"]))
    base = state.predict(head, p)
    n = len(labels)
    y = val["y"]
    metrics = drift.score_projection(head, val, base[n:])
    default = np.mean((base[:n]-labels)**2)
    if shadow is None or h.get("regional") or h.get("types"):
        return np.full(len(GRID), default)
    result = np.empty(len(GRID))
    mask = train["new"] & (train["x"][:, 6] > 0.)
    splits = np.array_split(np.argsort(y, kind="stable"), min(5, len(y)))
    for prior in np.unique(GRID[:, 3]):
        rate, support = renew._tail(head, train["x"][mask], train["y"][mask], prior)
        info = dict(shadow, rate=rate, evidence=support)
        group = GRID[:, 3] == prior
        settings = GRID[group].T[:, :, None]
        read = renew._read(head, p, base[None], info, settings)
        read = np.broadcast_to(read, (int(group.sum()), len(p)))
        square = (read[:, n:]-y)**2
        rmse = lambda ids: np.sqrt(square[:, ids].mean(axis=1))
        trial = dict(rmse=rmse(slice(None)), historic_rmse=rmse(~val["new"]),
                     fresh_rmse=rmse(val["new"]), worst_loss=np.max([rmse(g) for g in splits], axis=0))
        # Match the scalar guard in the submitted estimator. A failed
        # temporary readout leaves the independently assessed clock intact.
        ok = ((trial["rmse"] <= 1.04*metrics["rmse"]+1.e-8)
              & (trial["historic_rmse"] <= 1.04*metrics["historic_rmse"]+1.e-8)
              & (trial["fresh_rmse"] <= metrics["fresh_rmse"]+.5*info["stride"])
              & (trial["worst_loss"] <= 1.10*metrics["worst_loss"]+1.e-8))
        if recovered:
            ok &= ((trial["rmse"] <= 1.20*recovered["rmse"]+1.e-8)
                   & (trial["historic_rmse"] <= 1.20*recovered["historic_rmse"]+1.e-8)
                   & (trial["worst_loss"] <= 1.40*recovered["worst_loss"]+1.e-8))
        result[group] = np.where(ok, np.mean((read[:, :n]-labels)**2, axis=1), default)
    return result


def release(tp, sp, y, vp, vy, checks, seen):
    ids = np.asarray(seen, dtype=np.int64)
    train = TrainingSplit(x=tp[ids], y=y[ids], projected=True, new=np.ones(len(seen), bool),
                          sha256=sha256(ids.tobytes()).hexdigest())
    val = dict(x=np.vstack((vp, sp[checks])), y=np.r_[vy, y[checks]])
    val["new"] = np.arange(len(val["y"])) == len(val["y"])-1
    return train, val


def advance(parent, train, val, before, key):
    if key == "A8":
        return parent, {}, None
    child = state.fit(parent, train, state.ADAPT[key])
    info = child.meta["signal_v5"].get("renewal")
    _, check = drift.select_update("C", parent, child, train, before, val)
    if not (check["passed"] and check["validation"]):
        return parent, check, None
    return child, check, info


def experiment(seed, projections, indices, grid):
    tp, sp, y, vp, vy = projections
    chunks = indices.reshape(5, 5)
    start = state.predict(seed.meta["signal_v5"], sp[chunks[0]])-y[chunks[0]]
    zero = float(np.mean(start**2))
    choices = ("A1", "A7", "A0", "A8", *renew.SPECS)
    paired = {key: [zero] for key in choices}
    streams = {key: [zero] for key in choices}
    errors, decisions = [], []
    for key in choices:
        seen, checks = [], []
        model = seed
        for step, (released, target) in enumerate(zip(chunks, chunks[1:])):
            checks.append(released[0])
            seen.extend(released[1:])
            train, val = release(tp, sp, y, vp, vy, checks, seen)
            before = drift.measure(model, val)

            def score(k):
                branch, verdict, shadow = advance(model, train, val, before, k)
                pred = state.predict(branch.meta["signal_v5"], sp[target])
                return branch, verdict, shadow, float(np.mean((pred-y[target])**2))

            if key == "A1":
                # Every counterfactual sees the exact same parent, validation
                # and released training rows. Follow carry regardless of scores.
                row = {}
                for k in choices:
                    branch, verdict, shadow, loss = score(k)
                    paired[k].append(loss)
                    row[k] = dict(adopted=branch is not model, reason=verdict.get("reason", "hold"),
                                  recovered=bool(verdict.get("recovered")))
                    if k == "A1":
                        retained = branch
                    if k == "A9" and grid:
                        if branch is model:
                            errors.append(np.full(len(GRID), loss))
                        else:
                            batch = score_grid(branch, train, val, sp[target], y[target], shadow,
                                               before if verdict.get("recovered") else None)
                            errors.append(batch)
                decisions.append(row)
                streams[key].append(paired[key][-1])
                branch = retained
                if grid:
                    for k, spec in renew.SPECS.items():
                        index, = np.flatnonzero((GRID == renew.PARAMS[spec["renew"]]).all(axis=1))
                        np.testing.assert_allclose(errors[-1][index], paired[k][-1], atol=1.e-8, rtol=1.e-8)
            else:
                branch, _, _, loss = score(key)
                streams[key].append(loss)
            if branch is not model:
                seen.clear()
                model = branch
    return dict(paired=paired, streams=streams, decisions=decisions), errors


def run(args, tmp):
    data = args.data/"C"
    cfg = json.loads((data/"baselines/configs/C.json").read_text())
    settings = {k: cfg[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}
    path = data/"public/train.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    full = read_dataset(path, "regression", [], extend=True)
    audit = read_dataset(path.with_name("validation.jsonl"), "regression", [], extend=True)
    if set(full["ids"]).intersection(audit["ids"]):
        raise ValueError("public training and validation overlap")
    units = state.sections(full["y"])
    if len(units) != 4 or min(map(len, units)) < 25:
        raise ValueError("expected four training engines")
    details, grid, source = [], [], []
    for i, unit in enumerate(units):
        src = tmp/"source.jsonl"
        src.write_bytes(b"".join(lines[j] for k, g in enumerate(units) if k != i for j in g))
        stats = {}
        train = TrainingSplit(read_dataset(src, "regression", [], extend=True, stats=stats), condition=stats)
        x, y = full["x"][unit], full["y"][unit]
        start = train["x"][:, :18]
        base = Model("regression", train["paths"], [], start, train["y"], **settings)
        base.meta["profile"] = "C"
        base.fit(start, train["y"], cfg["epochs"])
        seed = state.fit(base, train, state.COLD[args.cold])
        original = signals.measure(base, audit)
        metric = signals.measure(seed, audit)
        if metric["rmse"] >= original["rmse"] or not signals.guard(original, metric):
            raise ValueError(f"cold start rejected in fold {i}")
        source.append(train["sha256"])
        projections = (state.project(seed, x), distill_v32.validation(seed, x), y,
                       distill_v32.validation(seed, audit["x"]), audit["y"])
        for mode, indices in plans(len(y), i, args.seeds):
            record, losses = experiment(seed, projections, indices, not args.no_grid)
            details.append(dict(engine=i, mode=mode, **record))
            grid.append(losses)
    output = dict(cold=args.cold, training_sources=source, seeds=args.seeds, traces_mse=details,
                  parameters=renew.PARAMS)
    totals = {}
    for group, mask in (("sparse", [r["mode"] == "sparse" for r in details]),
                        ("fixed", [not r["mode"].isdigit() for r in details]),
                        ("random", [r["mode"].isdigit() for r in details])):
        subset = [r for r, ok in zip(details, mask, strict=True) if ok]
        if not subset:
            continue
        bucket = totals[group] = dict(count=len(subset))
        for field in ("paired", "streams"):
            values = np.array([list(r[field].values()) for r in subset])
            bucket[field] = {k: np.sqrt(m).tolist()
                             for k, m in zip(subset[0][field], values.mean(axis=0), strict=True)}
            if field == "paired":
                bucket["oracle"] = np.sqrt(values.min(axis=1).mean(axis=0)).tolist()
        if not args.no_grid:
            bucket["grid_rmse"] = np.sqrt(np.mean(np.array(grid)[mask], axis=0)).T.tolist()
        print(group, "A1 / A9 / A10 / A11")
        print(np.round([bucket["streams"][key] for key in ("A1", *renew.SPECS)], 4))
    if not args.no_grid:
        output["grid"] = GRID.tolist()
    return dict(output, results=totals)


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cold", choices=tuple(state.COLD), default="A1")
    parser.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    parser.add_argument("--no-grid", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        results = run(args, Path(folder))
    with args.output.open("x") as f:
        json.dump(results, f, allow_nan=False)
        f.write("\n")
