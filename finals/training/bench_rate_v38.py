"""Four-device paired S2 test, with one common cold fit per held-out device."""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import bench_renew_v36 as bench
import rate_v38

ACTIONS = {"A14": bench.arrival.SPECS["A14"], "A15": rate_v38.SPECS["A15"]}


def fold(seed, projection, device, seeds):
    tp, sp, y, vp, vy = projection
    rows = []
    for mode, ids in bench.plans(len(y), device, seeds):
        train, val = bench.release(tp, sp, y, vp, vy, [ids[0]], ids[1:5])
        before = bench.drift.measure(seed, val)
        gaps = np.diff(np.sort(train["y"]))
        row = dict(mode=mode, device=device, gap_cv=float(gaps.std()/gaps.mean()))
        for name, spec in ACTIONS.items():
            child = bench.state.fit(seed, train, spec)
            after, verdict = bench.drift.select_update("C", seed, child, train, before, val)
            model = seed
            if verdict["passed"] and verdict["validation"]:
                model = child
                actual = bench.drift.measure(child, val)
                np.testing.assert_allclose(actual["rmse"], after["rmse"], atol=1.e-9, rtol=0.)
            target = ids[5:10]
            pred = bench.state.predict(model.meta["signal_v5"], sp[target])
            row[name] = float(np.mean((pred-y[target])**2))
        rows.append(row)
    return rows


def summary(rows):
    result = {}
    for kind in ("fixed", "random"):
        group = [r for r in rows if r["mode"].isdigit() == (kind == "random")]
        if not group:
            continue
        device = np.array([r["device"] for r in group])
        mse = np.array([[r[a] for a in ACTIONS] for r in group])
        values = dict(count=len(group), oracle=float(np.sqrt(mse.min(1).mean())),
                      improved=int(np.sum(mse[:, 1] < mse[:, 0]-1.e-8)),
                      worse=int(np.sum(mse[:, 1] > mse[:, 0]+1.e-8)))
        for idx, name in enumerate(ACTIONS):
            values[name] = dict(s2=float(np.sqrt(mse[:, idx].mean())),
                                worst=float(np.sqrt(mse[:, idx].max())),
                                by_device=[float(np.sqrt(mse[device == d, idx].mean()))
                                           for d in np.unique(device)])
        result[kind] = values
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", type=int)
    parser.add_argument("--seeds", type=int, nargs="+", default=range(64191, 64231))
    parser.add_argument("--cold", choices=("A12", "A16"), default="A16")
    args = parser.parse_args()
    with TemporaryDirectory() as folder, patch.dict(bench.state.COLD36, bench.state.COLD38), \
            patch.object(bench, "fold", fold), \
            patch.object(bench, "summary", summary):
        report = bench.run(args, Path(folder))
    with args.output.open("x") as output:
        json.dump(report, output, allow_nan=False)
    print(json.dumps(report["summary"]))
