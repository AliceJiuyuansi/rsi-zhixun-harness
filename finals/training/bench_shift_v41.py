"""First C update under additive sensor drift. Run on each release checkout.

Use training devices only, shifting the held-out device in directions
estimated from other devices. The public validation split is for selection
only. Fixed launch and update actions, no sampler or score feedback.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench_update_v39 import bench, SEEDS
from bench_cold_v36 import fit_start
import life_state

state = bench.state


def stress(data, tmp, seeds):
    cfg = json.loads((data/"C/baselines/configs/C.json").read_bytes())
    source = data/"C/public/train.jsonl"
    raw = source.read_bytes().splitlines(keepends=True)
    full = bench.read_dataset(source, "regression", [], extend=True)
    audit = bench.read_dataset(source.with_name("validation.jsonl"), "regression", [], extend=True)
    assert set(full["ids"]).isdisjoint(audit["ids"])
    rows = []
    for d, held in enumerate(state.sections(full["y"])):
        parent, train = fit_start(tmp, raw, np.setdiff1d(np.arange(len(raw)), held), cfg)
        seed = state.fit(parent, train, state.COLD38["A16"])
        head = seed.meta["signal_v5"]
        vp = bench.distill_v32.validation(seed, audit["x"])
        z = life_state._flight(head, train["x"])-head["mean"]
        sy = train["y"]
        centers = np.stack([np.median(z[g[sy[g] > .75*sy[g].max()]], axis=0)
                            for g in state.sections(sy)])
        y = full["y"][held]
        for direction in centers-centers.mean(0):
            for scale in (-2., -1., 1., 2.):
                moved = full["x"][held].copy()
                for offset in (73, 140, 207):
                    moved[:, offset:offset+12] += scale*direction
                p = state.project(seed, moved)
                for key, ids in bench.plans(len(y), d, seeds):
                    if not key.isdigit():
                        continue
                    fit, val = bench.release(p, p, y, vp, audit["y"], [ids[0]], ids[1:5])
                    val["projected"] = True
                    before = bench.drift.measure(seed, val)
                    child = state.fit(seed, fit, state.menu38(head, 4)["A15"])
                    _, verdict = bench.drift.select_update("C", seed, child, fit, before, val)
                    chosen = child if verdict["passed"] and verdict["validation"] else seed
                    q = ids[5:10]
                    prediction = state.predict(chosen.meta["signal_v5"], p[q])
                    rows.append((d, prediction-y[q]))
    devices = np.array([d for d, _ in rows])
    err = np.array([r for _, r in rows])
    return dict(n=len(rows), rmse=float(np.sqrt(np.mean(err**2))), bias=float(err.mean()),
                worst=float(np.sqrt(np.mean(err**2, axis=1).max())),
                devices=[float(np.sqrt(np.mean(err[devices == d]**2))) for d in np.unique(devices)])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("--fresh", action="store_true")
    args = cli.parse_args()
    seeds = tuple(range(811100, 811118)) if args.fresh else SEEDS+tuple(range(41033, 41042))
    with TemporaryDirectory() as folder:
        print(json.dumps(stress(args.data, Path(folder), seeds), indent=2, allow_nan=False))
