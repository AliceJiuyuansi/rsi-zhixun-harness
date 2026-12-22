"""Replay the first C update under raw gain shifts on training engines.

Run unchanged on each checkout. Reuse the same fixed actions, held-device
folds and ordering as bench_overlay_v40. No validation rows enter fitting.
"""
from argparse import ArgumentParser
from collections import defaultdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench_gas_v43 import physical, row, decode_signal, ds, fit_start, life_state, read_dataset
from bench_sensor_v43 import SENSORS
from bench_update_v39 import SEEDS, bench


def shifts(h, train):
    y = train["y"]
    z = life_state._flight(h, train["x"])-h["mean"]
    centers = np.stack([np.median(z[g[y[g] > .75*y[g].max()]], axis=0)
                        for g in ds.sections(y)])
    for amplitude in (.5, 1., 2.):
        for direction in centers-centers.mean(0):
            for sign in (-1., 1.):
                yield "gas", physical(sign*amplitude*direction)
    for col in SENSORS:
        for sign in (-1., 1.):
            factor = np.ones(18)
            factor[col] += sign*.001
            yield "sensor", factor


def summarize(rows):
    a = np.asarray(rows)
    return dict(n=len(a), bias=float(a.mean()), rmse=float(np.sqrt((a*a).mean())),
                over_rmse=float(np.sqrt((a.clip(0.)**2).mean())),
                worst=float(np.sqrt((a*a).mean(1).max())))


def evaluate(data, tmp, seeds):
    source = data/"C/public/train.jsonl"
    cfg = json.loads((data/"C/baselines/configs/C.json").read_bytes())
    raw = source.read_bytes().splitlines(keepends=True)
    full = read_dataset(source, "regression", [], extend=True)
    val = read_dataset(source.with_name("validation.jsonl"), "regression", [], extend=True)
    assert not set(full["ids"]) & set(val["ids"])
    out = defaultdict(list)
    for d, held in enumerate(ds.sections(full["y"])):
        train_ids = np.setdiff1d(np.arange(len(raw)), held)
        parent, train = fit_start(tmp, raw, train_ids, cfg)
        model = ds.fit(parent, train, ds.COLD38["A16"])
        vp = bench.distill_v32.validation(model, val["x"])
        h = model.meta["signal_v5"]
        inputs = [json.loads(raw[i])["inputs"] for i in held]
        observations = [(v, decode_signal(v)) for v in inputs]
        y = full["y"][held]
        for name, gain in shifts(h, train):
            x = np.vstack([row(v, s, gain) for v, s in observations])
            tp, sp = ds.project(model, x), bench.distill_v32.validation(model, x)
            for mode, ids in bench.plans(len(y), d, seeds):
                if not mode.isdigit():
                    continue
                t, v = bench.release(tp, sp, y, vp, val["y"], [ids[0]], ids[1:5])
                v["projected"] = True
                before = bench.drift.measure(model, v)
                child = ds.fit(model, t, ds.menu38(h, 4)["A15"])
                _, result = bench.drift.select_update("C", model, child, t, before, v)
                active = child if result["passed"] and result["validation"] else model
                selected = active.meta["signal_v5"]
                q = ids[5:10]
                pred = ds.predict(selected, sp[q])
                np.testing.assert_allclose(pred[0], ds.predict(selected, sp[q[:1]])[0],
                                           atol=1.e-8, rtol=0.)
                err = pred-y[q]
                for key in (name, "all", "engine_"+str(d)):
                    out[key].append(err)
                if abs(t["x"][:, 9].mean()) < .85:
                    out["weak"].append(err)
    return {k: summarize(group) for k, group in out.items()}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = cli.parse_args()
    with TemporaryDirectory() as tmp:
        print(json.dumps(evaluate(args.data, Path(tmp), args.seeds), indent=2, allow_nan=False))
