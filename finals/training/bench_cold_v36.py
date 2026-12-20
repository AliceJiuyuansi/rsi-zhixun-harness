"""C holdout by complete engine, comparing lifetime, scale, flight and its raw clock.

Run with the v4 root containing C/. Add --stress to retrain on two engines,
sparse sources and de-linked operating ranges. Public validation is evaluated
after all full-data fits. The benchmark neither queries nor trains a sampler.
"""
from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time

import numpy as np

from bench_cold_v35 import (aggregate, serve, weights, read_dataset, TrainingSplit,
                            Model, state, drift, signals)


HEADS = {"lifetime": "A1", "scale": "A12", "flight": "A13"}
METHODS = (*HEADS, "independent")


def summary(errors, masks):
    out = aggregate(errors)
    scores = []
    for device, e in enumerate(errors):
        row = []
        for seed in range(36800, 36900):
            idx = np.random.default_rng([seed, device]).choice(len(e), 25, replace=False)
            row.append(float(np.mean(e[np.sort(idx)[:5]]**2)))
        scores.append(row)
    out["extra36"] = dict(rmse=float(np.sqrt(np.mean(scores))), worst=float(np.sqrt(np.max(scores))),
                          device=np.sqrt(np.mean(scores, axis=1)).tolist(), windows=int(np.size(scores)))
    all_errors = np.concatenate(errors)
    selected = all_errors[np.concatenate(masks)]
    out["novel"] = dict(rows=len(selected), per_device=[int(m.sum()) for m in masks],
                        rmse=float(np.sqrt(np.mean(selected**2))) if len(selected) else None)
    out["full"] = float(np.sqrt(np.mean(all_errors**2)))
    return out


def fit_start(tmp, raw, ids, cfg):
    src = tmp/"visible.jsonl"
    src.write_bytes(b"".join(raw[i] for i in ids))
    stats = {}
    train = TrainingSplit(read_dataset(src, "regression", [], extend=True, stats=stats), condition=stats)
    kwargs = {k: cfg[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}
    x, y = train["x"][:, :18], train["y"]
    parent = Model("regression", train["paths"], [], x, y, **kwargs)
    parent.meta["profile"] = "C"
    parent.fit(x, y, cfg["epochs"])
    return parent, train


def benchmark(data, tmp, raw, groups, cfg):
    file = data/"public/validation.jsonl"
    val = read_dataset(file, "regression", [], extend=True)
    errors = {k: [] for k in METHODS}
    result = {k: dict(cpu=[], bytes=[], max_difference=0.) for k in HEADS}
    result["independent"] = {}
    masks, support = [], []
    for i in range(len(groups)+1):
        ids = np.concatenate([g for k, g in enumerate(groups) if k != i])
        parent, train = fit_start(tmp, raw, ids, cfg)
        if set(train["ids"]).intersection(val["ids"]):
            raise ValueError("public splits overlap")
        if i < len(groups):
            file = tmp/"holdout.jsonl"
            file.write_bytes(b"".join(raw[idx] for idx in groups[i]))
            test = read_dataset(file, "regression", [], extend=True)
            if set(test["ids"]).intersection(train["ids"]):
                raise ValueError("training and held engine overlap")
        else:
            file, test = data/"public/validation.jsonl", val
        queries = [json.loads(line) for line in file.read_bytes().splitlines()]
        pred = {}
        for name, key in HEADS.items():
            model = state.fit(parent, train, state.COLD36[key])
            checkpoint = tmp/f"{i}-{key}"/"model.npz"
            checkpoint.parent.mkdir()
            model.save(checkpoint)
            out = result[name]
            out["bytes"].append(checkpoint.stat().st_size)
            start = process_time()
            pred[name] = serve(checkpoint, queries)
            out["cpu"].append(process_time()-start)
            p = drift.project(model, test["x"], serving=True)
            batch = drift.corrected(model.meta, p)
            np.testing.assert_allclose(batch, pred[name], rtol=0., atol=1.e-8)
            out["max_difference"] = max(out["max_difference"], float(np.max(abs(batch-pred[name]))))
            if i == len(groups):
                score, before = signals.measure(model, val), signals.measure(parent, val)
                out["valid_guard"] = bool(score["rmse"] < before["rmse"] and signals.guard(before, score))
            if name == "flight":
                pred["independent"] = p[:, 18]
                novel = (p[:, 4] > .55) & (p[:, 8] >= 1.)
                support.append(dict(rows=len(p), supported=int(np.sum(p[:, 19] > 0.)),
                                    novel=int(novel.sum()), active=int(np.sum(abs(batch-pred["scale"]) > 1.e-7))))
        if i < len(groups):
            masks.append(novel)
        for name in METHODS:
            e = pred[name]-test["y"]
            if i < len(groups):
                errors[name].append(e)
            else:
                result[name]["validation"] = dict(rmse=float(np.sqrt(np.mean(e**2))),
                                                  novel=float(np.sqrt(np.mean(e[novel]**2))) if novel.any() else None)
    for name in METHODS:
        result[name].update(summary(errors[name], masks))
    return dict(metrics=result, coverage=support)


def perturbations(groups, features):
    for j, pair in enumerate(combinations(range(len(groups)), 2)):
        yield "pair", np.concatenate([groups[k] for k in pair]), [i for i in range(4) if i not in pair], None
    for i, target in enumerate(groups):
        source = [g for j, g in enumerate(groups) if j != i]
        idx = np.concatenate(source)
        for k in range(6):
            rng = np.random.default_rng(360100+100*i+k)
            keep = [1.]*4
            if k < 3:
                keep[(i+1+k)%4] = .65
            else:
                keep = [(.92, .84, .76)[k-3]]*4
            sparse = []
            for j, g in enumerate(groups):
                if j != i:
                    drop = rng.choice(g[1:-1], int((1.-keep[j])*len(g)), replace=False)
                    sparse.extend(np.setdiff1d(g, drop))
            yield "sparse", np.asarray(sparse), [i], None
        for k in range(4):
            # Remove one tail of mean altitude or Mach from each training fold.
            field = features[:, k%2]
            cut = np.quantile(field[idx], .65 if k < 2 else .35)
            keep = field <= cut if k < 2 else field >= cut
            train = np.concatenate([np.unique(np.r_[g[0], g[keep[g]], g[-1]]) for g in source])
            yield "shift", train, [i], ~keep[target]


def stress(data, tmp, raw, groups, cfg):
    import cold_v35
    x = read_dataset(data/"public/train.jsonl", "regression", [], extend=True)["x"]
    out = {}
    for tag, ids, targets, tail in perturbations(groups, x):
        parent, train = fit_start(tmp, raw, ids, cfg)
        child = state.fit(parent, train, state.COLD36["A13"])
        h = child.meta["signal_v5"]
        for i in targets:
            g = groups[i]
            if np.intersect1d(ids, g).size:
                raise ValueError("holdout leakage")
            p = drift.project(child, x[g], serving=True)
            ref = dict(h)
            ref.pop("independent")
            base = state.predict(ref, p[:, :18])
            prev = cold_v35.cold(dict(ref, scale=True), np.column_stack((p[:, :18], p[:, 20])), base)
            pred = np.column_stack((base, prev, state.predict(h, p), p[:, 18]))
            err = (pred-np.array([json.loads(raw[j])["answer"] for j in g])[:, None])**2
            w = weights(len(g))["uniform"]
            out.setdefault(tag, []).append(w@err)
            if tail is not None and np.sum(w[tail]) > 0.:
                out.setdefault("excluded_tail", []).append((w[tail]@err[tail])/w[tail].sum())
    return {key: {m: dict(folds=len(rows), rmse=float(np.sqrt(a.mean())),
                          worst=float(np.sqrt(a.max())), wins_vs_scale=int(np.sum(a < np.asarray(rows)[:, 1]-1.e-8)))
                  for m, a in zip(METHODS, np.asarray(rows).T)} for key, rows in out.items()}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--stress", action="store_true")
    options = parser.parse_args()
    root = options.data/"C"
    cfg = json.loads((root/"baselines/configs/C.json").read_bytes())
    raw = (root/"public/train.jsonl").read_bytes().splitlines(keepends=True)
    groups = state.sections(np.array([json.loads(line)["answer"] for line in raw]))
    if len(groups) != 4 or min(map(len, groups)) < 25:
        raise ValueError("expected four v4 training engines")
    with TemporaryDirectory() as path:
        result = benchmark(root, Path(path), raw, groups, cfg)
        if options.stress:
            result["stress"] = stress(root, Path(path), raw, groups, cfg)
        print(json.dumps(result, indent=2, allow_nan=False))
