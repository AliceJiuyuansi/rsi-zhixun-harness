"""Matched v29/v30 cold starts, four held engines from C/public/train.jsonl.

Run python -B training/health_oracle_v30.py DATA > health.json from finals.
The first five flights of a 25-point grid and a contiguous start are separate,
overlapping diagnostics. Frozen S2 excludes all updates. Every Oracle and
tail mask uses answers only after predictions and is unavailable for routing.
"""
from argparse import ArgumentParser, SUPPRESS
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from health_oracle_v29 import oracle, paired
from oracle_v25 import ROOT, digest, schedules

OLD, NEW = "lora_ver29", "lora_ver30"
ACTIONS = ("A7", "A5", "A3", "A4", "A6")
BASELINE = "v29_A3"
EPS = 1.e-7


def worker(data, root, version, tmp):
    archive = root/"dist"/(version+".zip")
    payload = archive.read_bytes()
    checksum = digest(payload)
    if f"{checksum}  {archive.name}" not in (root/"SHA256SUMS").read_text().splitlines():
        raise ValueError("unverified ZIP")
    with ZipFile(BytesIO(payload)) as source:
        source.extractall(tmp)
    sys.path.insert(0, str(tmp/"src"))
    import decision
    import device_state as state
    from baselines.data import read_dataset
    from baselines.model import Model
    from evidence import TrainingSplit

    if decision.VERSION != version:
        raise ValueError("wrong policy in ZIP")
    config = (data/"C/baselines/configs/C.json").read_bytes()
    cfg = json.loads(config)
    settings = {k: cfg[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}
    path = data/"C/public/train.jsonl"
    raw = path.read_bytes().splitlines(keepends=True)
    # Answers only delimit complete devices here. Neither IDs nor positions
    # become input features. The held split never accumulates fit statistics.
    targets = np.array([json.loads(row)["answer"] for row in raw])
    units = np.split(np.arange(len(raw)), np.flatnonzero(np.diff(targets) > 0)+1)
    if len(units) != 4 or min(map(len, units)) < 25:
        raise ValueError("expected four complete v4 training engines")
    folds, errors = [], {"sparse": [], "early": []}
    for i, unit in enumerate(units):
        fit, held = tmp/"fit.jsonl", tmp/"held.jsonl"
        fit.write_bytes(b"".join(raw[j] for k, g in enumerate(units) if k != i for j in g))
        held.write_bytes(b"".join(raw[j] for j in unit))
        stats = {}
        source = read_dataset(fit, "regression", [], extend=True, stats=stats)
        test = read_dataset(held, "regression", [], source["paths"], extend=True)
        if len(source["paths"]) != 18 or not set(source["ids"]).isdisjoint(test["ids"]):
            raise ValueError("unexpected C schema or overlapping train and held IDs")
        train = TrainingSplit(source, condition=stats)
        x, y = test["x"], test["y"]
        base_x = train["x"][:, :18]
        base = Model("regression", train["paths"], [], base_x, train["y"], **settings)
        base.meta["profile"] = "C"
        base.fit(base_x, train["y"], cfg["epochs"])
        checkpoint = tmp/f"base-{i}.npz"
        base.save(checkpoint)
        parent = digest(checkpoint.read_bytes())
        predictions = {"starter": base.predict(x[:, :18])}
        for action in (ACTIONS if version == NEW else ("A3",)):
            model = state.fit(base, train, state.INITIAL[action])
            h = model.meta["signal_v5"]
            p = state.project(model, x)
            if p.shape[1] != (17 if action == "A6" else 14):
                raise ValueError("missing dynamic or directional projection")
            actual = state.predict(h, p)
            np.testing.assert_allclose(p[:, 5], predictions["starter"], atol=EPS, rtol=0.)
            np.testing.assert_allclose(actual, model.predict(x), atol=EPS, rtol=0.)
            np.testing.assert_allclose(actual[:1], model.predict(x[:1]), atol=EPS, rtol=0.)
            if actual.shape != y.shape or not np.isfinite(actual).all() or np.any(actual < 0.):
                raise ValueError("invalid deployed prediction")
            if version == OLD:
                predictions[BASELINE] = actual
            else:
                predictions[action] = actual
                if action == "A6":
                    prior = state.health_v29.readout(h, p)[0]
                    np.testing.assert_allclose(prior, predictions["A3"], atol=EPS, rtol=0.)
                    predictions["phase"] = p[:, 14]
                    predictions["raw_dynamic"] = p[:, 15]
                    predictions["auxiliary"] = p[:, 16]
            check = tmp/f"after-{i}-{action}.npz"
            base.save(check)
            if digest(check.read_bytes()) != parent:
                raise ValueError("starting model changed during branch fit")
        scored = {}
        for mode, ids in schedules(np.arange(len(unit))):
            if mode not in errors:
                continue
            ids = ids[:10]
            scored[mode] = digest(b"".join(raw[j] for j in unit[ids]))
            errors[mode].append({name: (pred[ids]-y[ids]).reshape(2, 5).tolist()
                                 for name, pred in predictions.items()})
        folds.append(dict(device=i, parent=parent, train=train["sha256"], held=test["sha256"],
                          n_train=len(train["y"]), n_held=len(y), scored=scored))
    pair = dict(train=digest(path.read_bytes()), config=digest(config), seed=cfg["seed"], folds=folds)
    return dict(archive=checksum, pair=pair, errors=errors)


def report(old, new, stage):
    def stack(rows, key):
        return np.asarray([fold[key][stage] for fold in rows])
    base = stack(old, BASELINE)
    errors = {BASELINE: base, **{k: stack(new, k) for k in new[0]}}
    if any(e.shape != (4, 5) or not np.isfinite(e).all() for e in errors.values()):
        raise ValueError("invalid held error table")
    np.testing.assert_allclose(errors["starter"], stack(old, "starter"), atol=EPS, rtol=0.)
    # Fix the difficult rows once using the reference version only.
    tail = np.zeros(base.shape, bool)
    tail.flat[np.argsort(-np.abs(base).ravel(), kind="stable")[:base.size//4]] = True
    np.testing.assert_allclose(errors["A3"], base, atol=EPS, rtol=0.)
    pools = {"legal": (*ACTIONS, "starter"), "pair": ("A3", "A6"),
             "unrestricted": ("A3", "phase", "raw_dynamic", "auxiliary")}
    return dict(metrics={k: paired(e, base, tail) for k, e in errors.items()},
                reference_max_abs_delta=float(np.max(np.abs(errors["A3"]-base))),
                oracle={k: oracle(errors, names, base, tail) for k, names in pools.items()})


def audit(data, root):
    runs = {}
    for version in (OLD, NEW):
        runs[version] = json.loads(subprocess.check_output(
            [sys.executable, "-B", __file__, data, "--root", root, "--worker", version]))
    old, new = runs.values()
    if old["pair"] != new["pair"]:
        raise ValueError("unpaired folds, source data, seed, schedule or starting checkpoint")
    modes = {name: {stage: report(old["errors"][name], new["errors"][name], j)
                    for j, stage in enumerate(("S1", "frozen_S2"))} for name in old["errors"]}
    return dict(protocol="Train-only leave-one-engine-out. No updates or validation selection. "
                         "Sparse uses a 25-flight grid, early uses the contiguous start. "
                         "S1 uses five flights, frozen_S2 the next five per engine. "
                         "Bias = prediction minus target. Tail = worst quarter by absolute v29 A3 error. "
                         "Individual dynamics are diagnostic. Starter denotes hold. All Oracles are hindsight, ties use first.",
                archives={v: run["archive"] for v, run in runs.items()}, **old["pair"], modes=modes)


if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      BASELINE_CPU_THREADS="1")
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--worker", choices=(OLD, NEW), help=SUPPRESS)
    args = cli.parse_args()
    if args.worker:
        with TemporaryDirectory() as folder:
            result = worker(args.data, args.root, args.worker, Path(folder))
    else:
        result = audit(args.data, args.root)
    print(json.dumps(result, allow_nan=False, indent=None if args.worker else 2))
