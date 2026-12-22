"""Stress the first update when source engines disagree.

Leave one public training engine out. Double one of the three remaining
source votes in the population curve, then rebuild its distilled table.
This is a sensitivity test, not independent equipment or a new fleet fit.
Use the same release schedule for each vote. Validation is for selection.
"""
from argparse import ArgumentParser
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench_release_v44 import ds, fit_start, bench, life_state, read_dataset, summarize


def fleets(model, train):
    head = model.meta["signal_v5"]
    for i in range(len(head["profiles"])):
        alt = deepcopy(model)
        h = alt.meta["signal_v5"]
        for field in (h["profiles"], h["curves"], h["life"]["curve"]):
            field.append(deepcopy(field[i]))
        life = np.asarray(h["profiles"])[:, 4]
        h.update(typical=float(life.mean()), scatter=float(life.std(ddof=1)))
        h["student"] = bench.distill_v32.fit(alt, train, ds.sections(train["y"]))
        yield alt


def stress(data, tmp, start, count):
    source = data/"C/public/train.jsonl"
    cfg = json.loads((data/"C/baselines/configs/C.json").read_bytes())
    raw = source.read_bytes().splitlines(keepends=True)
    full, val = (read_dataset(f, "regression", [], extend=True)
                 for f in (source, source.with_name("validation.jsonl")))
    assert not set(full["ids"]) & set(val["ids"])
    out = defaultdict(list)
    rates = dict(adopted=0, trend_active=0, changed_windows=0, changed_rows=0,
                 better=0, worse=0)
    for d, held in enumerate(ds.sections(full["y"])):
        train_ids = np.setdiff1d(np.arange(len(raw)), held)
        parent, train = fit_start(tmp, raw, train_ids, cfg)
        base = ds.fit(parent, train, ds.COLD38["A16"])
        h = base.meta["signal_v5"]
        z = life_state._flight(h, train["x"])-h["mean"]
        sy = train["y"]
        centers = np.stack([np.median(z[g[sy[g] > .75*sy[g].max()]], axis=0)
                            for g in ds.sections(sy)])
        shifts = [np.zeros(12)] + [a*v for v in centers-centers.mean(0) for a in (-2., -1., 1., 2.)]
        y = full["y"][held]
        for model in fleets(base, train):
            vp = bench.distill_v32.validation(model, val["x"])
            for j, shift in enumerate(shifts):
                x = full["x"][held].copy()
                for offset in (73, 140, 207):
                    x[:, offset:offset+12] += shift
                tp, sp = ds.project(model, x), bench.distill_v32.validation(model, x)
                for mode, ids in bench.plans(len(y), d, range(start, start+count)):
                    if not mode.isdigit():
                        continue
                    pos = (int(mode)-start) % 5
                    t, v = bench.release(tp, sp, y, vp, val["y"], [ids[pos]], np.delete(ids[:5], pos))
                    v["projected"] = True
                    before = bench.drift.measure(model, v)
                    child = ds.fit(model, t, ds.menu38(model.meta["signal_v5"], 4)["A15"])
                    weak = (child.meta["signal_v5"].get("renewal") or {}).get("weak44", 0.)
                    _, verdict = bench.drift.select_update("C", model, child, t, before, v)
                    selected = child if verdict["passed"] and verdict["validation"] else model
                    q = ids[5:10]
                    head = selected.meta["signal_v5"]
                    err = ds.predict(head, sp[q])-y[q]
                    review = verdict.get("rate", {})
                    rates["adopted"] += int(review.get("active", False))
                    if review.get("trend_active"):
                        import update_v39
                        audit = update_v39.compare_readout(head, sp[q], y[q])
                        rates["trend_active"] += 1
                        rates["changed_windows"] += int(audit["changed"] != 0)
                        rates["changed_rows"] += audit["changed"]
                        rates["better"] += int(audit["current"] < audit["previous"]-1.e-7)
                        rates["worse"] += int(audit["current"] > audit["previous"]+1.e-7)
                    for key in ("all", "engine_"+str(d), "shift" if j else "ordinary",
                                "position_"+str(pos), "weak" if weak > .5 else "rest"):
                        out[key].append(err)
                    if weak > .5:
                        out["weak_engine_"+str(d)].append(err)
    return dict({k: summarize(group) for k, group in out.items()}, readout=rates)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("--start", type=int, default=6852101)
    cli.add_argument("--count", type=int, default=10)
    args = cli.parse_args()
    with TemporaryDirectory() as tmp:
        print(json.dumps(stress(args.data, Path(tmp), args.start, args.count), indent=2, allow_nan=False))
