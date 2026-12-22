"""Test previously eligible short-life C routes with fresh release schedules.

Reuse bench_oracle_v48 to keep origins, scoring and operating shifts fixed.
The prefilter depends only on the four fitting rows and source estimates.
The summary then uses only flags from the reference checkout for grouping.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import bench_oracle_v48 as panel


evaluate_all = panel.evaluate


def shortlist(model, arrays, key, ids, position):
    tp, _, labels, _, _ = arrays
    train = np.delete(ids[:5], position)
    signal = tp[train]
    head = model.meta["signal_v5"]
    if (signal[:, 7].mean() > 1. or abs(signal[:, 9].mean()) >= .95
            or signal[:, 8].mean() <= 0. or labels[train].max() >= head["typical"]):
        return None
    return evaluate_all(model, arrays, key, ids, position)


def run(payload):
    panel.evaluate = shortlist
    return [r for r in panel.run_one(payload) if r is not None]


def report(old, new):
    assert [(r["key"], r["pos"]) for r in old] == [(r["key"], r["pos"]) for r in new]
    results = {}
    for name, test in [("all", lambda r: True), ("original_fleet", lambda r: r["key"][1] == 0),
                       ("original_sensor", lambda r: r["key"][2] == 0),
                       ("leading", lambda r: r["pos"] == 0),
                       ("trailing", lambda r: r["pos"] == 4)]:
        idx = [i for i, r in enumerate(old) if r["active"] and r["progress"] and r["short"] and test(r)]
        if not idx:
            continue
        err = np.array([[rows[i]["error"][0][:5] for i in idx] for rows in (old, new)])
        loss = (err**2).mean(2)
        keys = [old[i]["key"] for i in idx]
        results[name] = dict(n=len(idx), devices=len(set(k[0] for k in keys)),
                             schedules=len(set((k[0], k[3]) for k in keys)),
                             rmse=np.sqrt(loss.mean(1)).tolist(),
                             worst=np.sqrt(loss.max(1)).tolist(),
                             better=int((loss[1]+1.e-8 < loss[0]).sum()),
                             worse=int((loss[0]+1.e-8 < loss[1]).sum()))
    return results


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--start", type=int, default=69074311)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    jobs = [(args.data, device, args.start+shift, args.count)
            for shift in (0, 1100, 2200) for device in range(4)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = sum(pool.map(run, jobs), [])
    with args.output.open("x") as file:
        json.dump(rows, file, allow_nan=False)
    if args.reference:
        print(json.dumps(report(json.loads(args.reference.read_bytes()), rows), indent=2, allow_nan=False))
