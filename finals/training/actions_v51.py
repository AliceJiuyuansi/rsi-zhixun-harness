"""Paired A14/A15/hold diagnostics. Future rows used only for scoring."""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np
import bench_oracle_v48 as panel


def arrival(job):
    original = panel.evaluate
    try:
        panel.evaluate = partial(original, action="A14")
        return panel.run_one(job)
    finally:
        panel.evaluate = original


def compare(rate, other):
    assert [(r["key"], r["pos"]) for r in rate] == [(r["key"], r["pos"]) for r in other]
    assert all(a["error"][2] == b["error"][2] for a, b in zip(rate, other))
    e = np.asarray([[r["error"][i][:5] for r in rows]
                    for rows, i in ((rate, 0), (other, 0), (rate, 2))])
    assert np.isfinite(e).all()
    loss = (e**2).mean(2)
    interval = np.array([r["interval"] for r in rate])
    weak_short = np.array([r["weak"] > .5 and r["short"] for r in rate])
    report = {}
    for name, mask in {
        "all": np.ones(len(rate), bool), "interval": interval,
        "weak_short": weak_short & interval,
        **{mode: np.array([r.get("mode") == mode for r in rate]) for mode in ("forward", "overlap")},
    }.items():
        if not mask.any():
            continue
        values = loss[:, mask]
        report[name] = dict(n=int(mask.sum()), rate_arrival_hold=np.sqrt(values.mean(1)).tolist(),
                            oracle=float(np.sqrt(values.min(0).mean())),
                            better_than_rate=[int(sum(v+1.e-8 < values[0])) for v in values[1:]])
    # Diagnostic only. Cross-fit a simple cost predictor on numeric prompt
    # fields, excluding the target engine and all its schedules as labels.
    # The simulator still builds each cold parent on the other engines.
    if all(r.get("features") for r in rate):
        x = np.asarray([r["features"] for r in rate], dtype=float)
        devices = np.asarray([r["key"][0] for r in rate])
        chosen = np.zeros(len(rate), dtype=int)
        folds = {}
        for d in np.unique(devices):
            fit = devices != d
            z = (x-x[fit].mean(0))/np.maximum(x[fit].std(0), 1.)
            z = z.clip(-3., 3.)
            response = loss[:, fit].T
            avg = response.mean(0)
            coef = np.linalg.solve(z[fit].T@z[fit]+fit.sum()*np.eye(z.shape[1]),
                                   z[fit].T@(response-avg))
            chosen[~fit] = (avg+z[~fit]@coef).argmin(1)
            measured = loss[chosen[~fit], np.flatnonzero(~fit)]
            folds[str(d)] = np.sqrt([loss[0, ~fit].mean(), measured.mean()]).tolist()
        actual = loss[chosen, np.arange(len(rate))]
        report["proxy"] = dict(rate_then_ridge=folds, counts=np.bincount(chosen, minlength=3).tolist(),
                               rmse=float(np.sqrt(actual.mean())))
    return report


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("rate", type=Path)
    cli.add_argument("arrival", type=Path)
    cli.add_argument("--start", type=int, required=True)
    args = cli.parse_args()
    if not args.arrival.exists():
        with ProcessPoolExecutor(4) as pool:
            jobs = [(args.data, d, args.start, 4) for d in range(4)]
            rows = sum(pool.map(arrival, jobs), [])
        with args.arrival.open("x") as stream:
            json.dump(rows, stream, allow_nan=False)
    print(json.dumps(compare(json.loads(args.rate.read_bytes()),
                             json.loads(args.arrival.read_bytes())), indent=2))
