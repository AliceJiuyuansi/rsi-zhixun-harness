"""Compare full and representative B fits on public v4 data.

Run python training/bench_b_sample_v37.py DATA from finals. Keep the action
fixed to forward. No cloud requests. Report the initial fit and its training
prefix probe only. Decode the same inputs once, outside the fit CPU timer.
"""
import argparse
import json
import os
from pathlib import Path
from statistics import mean, median
import sys
from time import process_time

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "BASELINE_CPU_THREADS"):
    os.environ[variable] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

import numpy as np

from b_sample_v37 import sample
from baselines.data import read_dataset
from baselines.model import Model
import drift
from evidence import TrainingSplit
import ims
from signals import PLANS


def rmse(a, b):
    return float(np.sqrt(np.mean((a-b)**2)))


def pair(train, val, n, repeats):
    x, y = train["x"], train["y"]
    part = TrainingSplit(x=x[:n], y=y[:n], ids=train["ids"][:n], sha256="benchmark")
    # The B spectral readout does not use the starting MLP's weights.
    parent = Model("regression", ims._SCHEMA, [], x[:n, :8], y[:n])
    parent.meta["profile"] = "B"
    cpu = {"full": [], "prototype": []}
    results = {}
    for i in range(repeats):
        for name in (reversed(cpu) if i % 2 else cpu):
            start = process_time()
            rows = sample(part) if name == "prototype" else part
            child = drift.fit(parent, rows, PLANS["B"]["A2"])
            cpu[name].append(process_time()-start)
            if i:
                continue
            report = dict(rows=len(rows["y"]), prefix=4*len(rows["y"])//5,
                          validation=rmse(drift.predict(child, val["x"]), val["y"]))
            if n < len(y):
                stop = n + 78
                report.update(forward=rmse(drift.predict(child, x[n:stop]), y[n:stop]))
            results[name] = report
    for name in cpu:
        results[name]["fit_cpu_seconds"] = median(cpu[name])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("expected at least one repeat")
    def read(split):
        return read_dataset(args.data/"B/public"/(split+".jsonl"), "regression", [],
                            ims._SCHEMA, extend=True)
    train, val = read("train"), read("validation")
    # Each cut predicts a single unseen block of 78 before adding any labels.
    # The development blocks need not be independent and share source rows.
    cuts = (1200, 1350, 1460, 1550, 1670, 1766, 1870, 1950, 2020)
    if max(cuts)+78 > len(train["y"]):
        raise ValueError("incomplete public B training file")
    trials = {n: pair(train, val, n, args.repeats) for n in cuts}
    summary = {k: {m: mean(row[k][m] for row in trials.values())
                   for m in ("validation", "forward", "fit_cpu_seconds")}
               for k in ("full", "prototype")}
    print(json.dumps(dict(fixed_action="forward", repeats=args.repeats,
                          complete=pair(train, val, len(train["y"]), args.repeats),
                          mean_over_cuts=summary, cuts=trials), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
