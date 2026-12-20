"""Search cold industrial heads with the ver33 prior held fixed.

Use four leave-one-engine-out splits of public training data. Each grid entry
has equal source mass. Shared transforms and normal equations are reused across
readouts. An independent public validation pass runs after selection only.
No LLM service or hidden evaluation. This isolates the added readouts from
subsequent changes to the fleet prior and candidate admission.
"""
import argparse
import csv
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from cold_v33 import digest, serve, weights


ROOT = Path(__file__).resolve().parents[1]
SENSORS = ("gas", "transient", "dynamic", "pressure", "mode", "cross", "all")
RATES = (-1., 0., 1., 2., 3., 4., 5., 6.)
RIDGES = np.logspace(-8, -1, 15).tolist()
WITHIN = (0., .4, .8, 1.)
POLICIES = list(product((.55, .70, .78), (3., 6.), (.25, .5, .75), (4., 12.)))
METRICS = ("uniform", "sparse", "early", "middle", "late", "full")


def source(engine, h, tr, x, p, base, target, weights, groups):
    q, phase, true = engine._source(h, tr, groups)
    a = {name: (engine._features(h, tr["x"], q, phase, name),
                engine._features(h, x, p[:, 1], p[:, 4], name)) for name in SENSORS}
    wm = weights(len(x))
    wm["full"] = np.full(len(x), 1./len(x))
    w = np.column_stack([wm[name] for name in METRICS]).astype(float)
    return dict(h=h, y=tr["y"], groups=groups, phase=phase, true=true, sensors=a, w=w,
                p=p, target=target, base=base)


def estimate(engine, fold, pars):
    key, _, _, rate = pars
    a, u = fold["sensors"][key]
    h, p = fold["h"], fold["p"]
    m = engine._solve(h, fold["y"], fold["groups"], a, fold["phase"], fold["true"], pars)
    move, error = engine._read(h, p, u, m, rate)
    low, cap, gain, spread = np.array(POLICIES).T[:, :, None]
    age = np.clip((p[:, 4]-low)/.2, 0., 1.)
    conf = age/np.hypot(1., error/spread)
    limit = np.minimum(cap, np.maximum(1., p[:, 3]))
    pred = np.clip(fold["base"]+gain*conf*np.clip(move, -limit, limit), 0., h["max_rul"])
    return pred


def measure(fold, pred):
    return ((pred-fold["target"])**2)@fold["w"]


def configure(engine, folds, out):
    base = np.array([measure(d, d["base"]) for d in folds])
    stamp = np.sqrt(base.mean(0))
    fits, policies = set(), set()
    with (out/"scores.csv").open("x", newline="") as stream:
        write = csv.writer(stream).writerow
        write(["sensors", "ridge", "within", "rate", "lower", "cap", "gain", "spread",
               *METRICS, *["uniform_"+str(i) for i in range(len(folds))],
               *["sparse_"+str(i) for i in range(len(folds))], "score"])
        for pars in product(SENSORS, RIDGES, WITHIN, RATES):
            pred = [estimate(engine, d, pars) for d in folds]
            fit_digest = sha256(np.round(np.column_stack(pred), 7).tobytes()).digest()
            fits.add(fit_digest)
            mse = np.array([measure(d, u) for d, u in zip(folds, pred, strict=True)])
            aggregate = np.sqrt(mse.mean(0))
            rel = aggregate/stamp
            # Equal-device risk, emphasis on first queries. Penalize regressions
            # across windows and the worst relative source deterioration.
            penalty = (np.sqrt(mse[:, :, :2]/base[:, None, :2])-1.).clip(0.).max((0, 2))
            score = rel @ np.array([.38, .27, .17, .08, .02, .08])
            score += .50*(rel-1.).clip(0.).sum(1)+.085*penalty
            digest = np.round(np.column_stack(pred), 7)
            for j, policy in enumerate(POLICIES):
                policies.add(sha256(digest[j].tobytes()).digest())
                write([*pars, *policy, *aggregate[j], *np.sqrt(mse[:, j, 0]),
                       *np.sqrt(mse[:, j, 1]), score[j]])
    return dict(base=stamp.tolist(), distinct_heads=len(fits), distinct_forecasts=len(policies),
                heads=len(SENSORS)*len(RIDGES)*len(WITHIN)*len(RATES), readouts=len(POLICIES))


def select(out, baseline):
    winners = {}
    eligible = {}
    with (out/"scores.csv").open() as stream:
        for row in csv.DictReader(stream):
            values = [float(row[key]) for key in METRICS]
            if any(v > old+1.e-10 for v, old in zip(values, baseline, strict=True)):
                continue
            rate = float(row["rate"])
            if rate > 0.:
                branch = "curve"
            elif rate < 0.:
                branch = "robust"
            elif row["sensors"] == "all":
                branch = "health"
            else:
                continue
            eligible[branch] = eligible.get(branch, 0)+1
            score = float(row["score"])
            if branch not in winners or score < winners[branch]["score"]:
                params = [row["sensors"]]+[float(row[key]) for key in
                                           ("ridge", "within", "rate", "lower", "cap", "gain", "spread")]
                winners[branch] = dict(score=score, params=params, rmse=values)
    return dict(winners=winners, eligible=eligible)


def build(data, tmp, held, engine):
    from baselines.data import read_dataset
    from baselines.model import Model
    import device_state
    import distill_v32
    from evidence import TrainingSplit

    path = data/"C/public/train.jsonl"
    cfg = json.loads((data/"C/baselines/configs/C.json").read_bytes())
    lines = path.read_bytes().splitlines(keepends=True)
    parts = device_state.sections(np.array([json.loads(line)["answer"] for line in lines]))
    if len(parts) != 4 or min(map(len, parts)) < 25:
        raise ValueError("expected four complete training trajectories")
    work = tmp/("validation" if held is None else f"source-{held}")
    work.mkdir()
    src = work/"train.jsonl"
    src.write_bytes(b"".join(lines[j] for i, g in enumerate(parts) if i != held for j in g))
    if held is None:
        test = path.with_name("validation.jsonl")
    else:
        test = work/"test.jsonl"
        test.write_bytes(b"".join(lines[j] for j in parts[held]))
    stats = {}
    tr = TrainingSplit(read_dataset(src, "regression", [], extend=True, stats=stats), condition=stats)
    groups = device_state.sections(tr["y"])
    audit = read_dataset(test, "regression", [], extend=True)
    if set(tr["ids"]).intersection(audit["ids"]):
        raise ValueError("training and query split overlap")
    settings = {k: cfg[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}
    x, y = tr["x"][:, :18], tr["y"]
    base = Model("regression", tr["paths"], [], x, y, **settings)
    base.meta["profile"] = "C"
    base.fit(x, y, cfg["epochs"])
    initial = work/"parent.npz"
    base.save(initial)
    child = device_state.fit(base, tr, device_state.INITIAL["A1"])
    ckpt = work/"model"/"model.npz"
    ckpt.parent.mkdir()
    child.save(ckpt)
    h = child.meta["signal_v5"]
    raw = audit["x"]
    p = distill_v32.validation(child, raw)
    pred = serve(ckpt, [json.loads(line) for line in test.read_bytes().splitlines()])
    np.testing.assert_allclose(device_state.predict(h, p), pred, rtol=0., atol=1.e-8)
    fold = source(engine, h, tr, raw, p, pred, audit["y"], weights, groups)
    fold.update(raw=raw, tr=tr, parent=digest(initial.read_bytes()), train=tr["sha256"])
    return fold


def audit(engine, fold, branch):
    h = fold["h"]
    model = dict(h, spec=dict(h["spec"], engine=branch))
    state = engine.fit(model, fold["tr"], fold["groups"])
    model["engine"] = json.loads(json.dumps(state, allow_nan=False))
    p, x = fold["p"], fold["raw"]
    extra = engine.project(model, x, p)
    single = np.vstack([engine.project(model, u[None], v[None])
                        for u, v in zip(x, p, strict=True)])
    np.testing.assert_allclose(extra, single, atol=1.e-8, rtol=0.)
    pred = engine.cold(model, np.column_stack((p, extra)), fold["base"])
    params = engine.PARAMETERS[branch]
    grid = estimate(engine, fold, params[:4])[POLICIES.index(params[4:])]
    np.testing.assert_allclose(grid, pred, atol=1.e-8, rtol=0.)
    return measure(fold, pred), float(np.max(abs(extra-single)))


def run(args, tmp):
    root = args.root.resolve()
    pkg = root/"dist/lora_ver33.zip"
    stamp = digest(pkg.read_bytes())
    if f"{stamp}  {pkg.name}" not in (root/"SHA256SUMS").read_text().splitlines():
        raise ValueError("invalid base package")
    with ZipFile(pkg) as z:
        z.extractall(tmp)
    sys.path[:0] = [str(tmp/"src"), str(root/"src")]
    import engine_v34 as engine
    args.output.mkdir(parents=True, exist_ok=False)
    folds = [build(args.data, tmp, i, engine) for i in range(4)]
    report = dict(base_archive=stamp, metrics=METRICS,
                  folds=[dict(parent=f["parent"], train=f["train"]) for f in folds])
    if not args.frozen_only:
        report["search"] = configure(engine, folds, args.output)
        report["selection"] = select(args.output, report["search"]["base"])
        for branch, params in engine.PARAMETERS.items():
            selected = report["selection"]["winners"][branch]["params"]
            assert selected[0] == params[0]
            np.testing.assert_allclose(selected[1:], params[1:], atol=1.e-14, rtol=1.e-12)
    # Only the frozen heads see evaluation on the separate validation split.
    full = build(args.data, tmp, None, engine)
    base = np.sqrt(np.mean([measure(d, d["base"]) for d in folds], axis=0))
    frozen = dict(A1=dict(rmse=base.tolist(),
                          validation=float(np.sqrt(measure(full, full["base"])[-1]))))
    for branch, params in engine.PARAMETERS.items():
        pairs = [audit(engine, d, branch) for d in folds]
        dev, delta = audit(engine, full, branch)
        mse = np.array([pair[0] for pair in pairs])
        frozen[branch] = dict(params=params, rmse=np.sqrt(mse.mean(0)).tolist(),
                              per_device=np.sqrt(mse).tolist(), validation=float(np.sqrt(dev[-1])),
                              max_row_delta=max([delta]+[pair[1] for pair in pairs]))
    report["frozen"] = frozen
    (args.output/"summary.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")
    for key, values in frozen.items():
        print(key, np.round(values["rmse"], 5), "validation", round(values["validation"], 5))


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--frozen-only", action="store_true")
    with TemporaryDirectory() as folder:
        run(parser.parse_args(), Path(folder))
