"""Replay a fixed first-release action under three disjoint sampling schemes.

A15 is T01, A17/A18/A19 are the trajectory alternatives. All use the
same train/validation partition, raw inputs and subsequent A10 requests.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from unittest.mock import patch
import bench_disjoint_v49 as replay
import atlas_v52 as atlas

original = replay.ds.fit


def run(args):
    action, job = args

    def fit(parent, train, spec):
        if (action in atlas.SPECS and spec == replay.ds.update_v39.SPECS["A15"]
                and atlas.eligible(parent.meta["signal_v5"], train)):
            spec = atlas.SPECS[action]
        return original(parent, train, spec)

    with patch.object(replay.ds, "fit", fit):
        return replay.fold(job)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--reference", type=Path)
    cli.add_argument("--action", choices=["A15", *atlas.SPECS], default="A17")
    cli.add_argument("--seed", type=int, default=527347)
    cli.add_argument("--count", type=int, default=16)
    args = cli.parse_args()
    with ProcessPoolExecutor(4) as pool:
        jobs = [(args.action, (args.data, d, args.seed, args.count)) for d in range(4)]
        rows = sum(pool.map(run, jobs), [])
    assert len(rows) == 60*args.count
    with args.output.open("x") as stream:
        json.dump(rows, stream, allow_nan=False)
    if args.reference:
        report = replay.compare(json.loads(args.reference.read_bytes()), rows)
        print(json.dumps(report, indent=2, allow_nan=False))
