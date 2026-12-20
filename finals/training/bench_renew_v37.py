"""Compare the first-release estimators on a shared, training-only cold model."""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import bench_renew_v36 as bench
import cold_v37
import renew_v36
import renew_v37


def fold(seed, projection, device, seeds):
    rows = []
    for mode, ids in bench.plans(len(projection[2]), device, seeds):
        row = dict(mode=mode, device=device)
        for layer in (renew_v36, renew_v37):
            # Reuse the same recursive validation and scalar-host checks as v36.
            actions = {"arrival": layer.SPECS["A14"], "ver35": bench.state.ADAPT["A9"]}
            with patch.object(bench.state, "renew_v37", layer), patch.object(bench, "ACTIONS", actions), \
                    patch.object(bench, "four_way", return_value=None):
                path = bench.stream(seed, projection, ids)["streams"]["arrival"]
            row[layer.__name__] = path["mse"]
        rows.append(row)
    return rows


def summary(rows):
    result = {}
    for kind in ("fixed", "random"):
        group = [r for r in rows if r["mode"].isdigit() == (kind == "random")]
        result[kind] = values = dict(count=len(group))
        devices = np.array([row["device"] for row in group])
        for name in ("renew_v36", "renew_v37"):
            mse = np.array([row[name] for row in group])
            values[name] = dict(stages=np.sqrt(mse.mean(0)).tolist(),
                                s2_worst=float(np.sqrt(mse[:, 0].max())),
                                s2_by_device=[float(np.sqrt(mse[devices == d, 0].mean()))
                                              for d in np.unique(devices)])
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", type=int)
    parser.set_defaults(seeds=range(64191, 64231), cold="A13")
    args = parser.parse_args()
    with TemporaryDirectory() as folder, patch.object(bench, "fold", fold), \
            patch.object(bench, "summary", summary), \
            patch.object(cold_v37, "predict", side_effect=lambda h, p, ref: ref):
        result = bench.run(args, Path(folder))
    with args.output.open("x") as file:
        json.dump(result, file, allow_nan=False)
    print(json.dumps(result["summary"]))
