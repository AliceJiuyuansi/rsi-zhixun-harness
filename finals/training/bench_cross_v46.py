"""Paired C transfer check under simultaneous gain errors.

Use A16, rate then balance and preserve every admission decision. Hold
out each source engine and perturb only its raw measurements. For every
device, use the same 15 release schedules under six multichannel shifts.
The validation split never contributes to a fit.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench_overlay_v40 import fold, summary
from bench_release_v44 import ds, fit_start, bench, read_dataset, row, decode_signal, SENSORS


def simulate(args):
    data, engine, seed = args
    cfg = json.loads((data/"C/baselines/configs/C.json").read_bytes())
    source = data/"C/public/train.jsonl"
    raw = source.read_bytes().splitlines(keepends=True)
    full, validation = [read_dataset(f, "regression", [], extend=True)
                        for f in (source, source.with_name("validation.jsonl"))]
    assert set(full["ids"]).isdisjoint(validation["ids"])
    test = ds.sections(full["y"])[engine]
    with TemporaryDirectory() as tmp:
        parent, train = fit_start(Path(tmp), raw, np.setdiff1d(np.arange(len(raw)), test), cfg)
        model = ds.fit(parent, train, ds.COLD38["A16"])
    vp = bench.distill_v32.validation(model, validation["x"])
    inputs = [json.loads(raw[i])["inputs"] for i in test]
    obs = [(v, decode_signal(v)) for v in inputs]
    rng = np.random.default_rng([seed, engine])
    records = []
    for amplitude in (.00025, .0005, .001):
        direction = np.zeros(18)
        direction[list(SENSORS)] = rng.uniform(-1., 1., len(SENSORS))
        for sign in (-1., 1.):
            gain = 1.+sign*amplitude*direction
            x = np.stack([row(v, wave, gain) for v, wave in obs])
            tp = ds.project(model, x)
            sp = bench.distill_v32.validation(model, x)
            projection = tp, sp, full["y"][test], vp, validation["y"]
            for item in fold(model, projection, engine, range(seed, seed+15)):
                if item["mode"].isdigit():
                    records.append(dict(item, scale=sign*amplitude))
    return records


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--seed", type=int, default=268521)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = sum(pool.map(simulate, [(args.data, i, args.seed) for i in range(4)]), [])
    assert len(rows) == 360
    report = summary(rows)["all_random"]
    with args.output.open("x") as stream:
        json.dump(dict(summary=report, rows=rows), stream, allow_nan=False)
    print(json.dumps(report, allow_nan=False))
