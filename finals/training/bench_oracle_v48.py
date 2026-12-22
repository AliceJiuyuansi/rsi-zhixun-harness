"""Measure task C's first-release alternatives on public training devices.

Use one immutable panel in separate processes for all versions. For each
window, move one validation slot across the five revealed flights, keep
the other four exclusively as training, and score the identical next five.
Profiles and shifts are fitted on three other training devices. No held-out
score enters training, thresholds, state or the next window.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench_fleet_v45 import fleets
from bench_release_v44 import ds, fit_start, bench, life_state, read_dataset, physical, row, decode_signal


def evaluate(model, arrays, key, ids, position, action="A15"):
    tp, sp, y, vp, vy = arrays
    t, v = bench.release(tp, sp, y, vp, vy, [ids[position]], np.delete(ids[:5], position))
    v["projected"] = True
    assert t["y"].size == 4 and v["new"].sum() == 1
    before = bench.drift.measure(model, v)
    h = model.meta["signal_v5"]
    import control_v35
    _, state, _ = control_v35.observe(model, t, before)
    features = []
    if "speed" in state:
        obs = control_v35.compact(dict(control=state, signal="update"), {}, ["arrival", "rate", "hold"])
        features = sum([obs[field] for field in ("speed", "wear", "err", "type", "cold")], [])
    child = ds.fit(model, t, ds.menu38(h, 4)[action])
    _, verdict = bench.drift.select_update("C", model, child, t, before, v)
    served = child if verdict["passed"] and verdict["validation"] else model
    actual = served.meta["signal_v5"]
    renewal = actual.get("renewal") or {}
    info = verdict.get("rate", {})
    points = np.vstack((sp[ids[5:10]], v["x"][v["new"]]))
    declared = ds.predict(actual, points)
    old = ds.predict(h, points)
    durable = ds.predict({k: val for k, val in actual.items() if k != "renewal"}, points)
    labels = np.r_[y[ids[5:10]], v["y"][v["new"]]]
    return dict(key=key, pos=position, features=features,
                mode=info.get("window_mode"), active=bool(info.get("active")), overlay=bool(info.get("overlay")),
                progress=bool(info.get("progress_active")),
                retained=bool(info.get("interval_retained")),
                interval=bool(info.get("interval_active")), gain=float(renewal.get("gain", 0)),
                weak=float(info.get("weak_route", 0)), novel=float(t["x"][:, 8].mean()),
                short=bool(renewal.get("lifetime", np.inf)<h["typical"]),
                aligned=bool(labels[-1] < t["y"].min()),
                error=np.stack((declared-labels, durable-labels, old-labels)).tolist())


def run_one(payload):
    data, device, start, count = payload
    path = data/"C/public/train.jsonl"
    cfg = json.loads((data/"C/baselines/configs/C.json").read_bytes())
    raw = path.read_bytes().splitlines(keepends=True)
    full, val = (read_dataset(p, "regression", [], extend=True)
                 for p in (path, path.with_name("validation.jsonl")))
    assert not set(full["ids"]) & set(val["ids"])
    held = ds.sections(full["y"])[device]
    with TemporaryDirectory() as tmp:
        parent, train = fit_start(Path(tmp), raw, np.setdiff1d(np.arange(len(raw)), held), cfg)
        base = ds.fit(parent, train, ds.COLD38["A16"])
    h = base.meta["signal_v5"]
    z = life_state._flight(h, train["x"])-h["mean"]
    sy = train["y"]
    centers = np.stack([np.median(z[g[sy[g]>.75*sy[g].max()]],axis=0) for g in ds.sections(sy)])
    centers -= centers.mean(0)
    inputs = [json.loads(raw[i])["inputs"] for i in held]
    obs = [(v, decode_signal(v)) for v in inputs]
    y = full["y"][held]
    # Unique healthy directions per device. Vary sensor gain on the
    # unprojected waveforms, before deriving static and dynamic features.
    rng = np.random.default_rng([start, device, 0])
    changes = [np.zeros(12)]
    for _ in range(4):
        coeff = rng.normal(size=len(centers))
        shift = (coeff/np.linalg.norm(coeff))@centers * rng.uniform(.5, 2.)
        changes.extend((shift, -shift))
    trajectories = [np.vstack([row(v,w,physical(change)) for v,w in obs]) for change in changes]
    plans = [(int(k), i) for k,i in bench.plans(len(y), device, range(start, start+count)) if k.isdigit()]
    rows = []
    for i, model in enumerate([base, *fleets(base, train)]):
        vp = bench.distill_v32.validation(model, val["x"])
        for j, x in enumerate(trajectories):
            projection = ds.project(model, x), bench.distill_v32.validation(model, x), y, vp, val["y"]
            for seed, ids in plans:
                for p in range(5):
                    rows.append(evaluate(model, projection, [device,i,j,seed], ids, p))
    return rows


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--start", type=int, default=4890271)
    cli.add_argument("--count", type=int, default=4)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = [(args.data,d,args.start,args.count)for d in range(4)]
        all_rows = sum(pool.map(run_one, jobs), [])
    assert len(all_rows) == 4*4*9*args.count*5
    with args.output.open("x") as out:
        json.dump(all_rows, out, allow_nan=False)
