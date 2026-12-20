"""Paired C SDK runs with a fixed selection policy, no sampler calls.

Pick a different output directory per invocation. Each worker imports a
single pinned archive. The device and schedule are only offline split keys.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from replay_transfer import replay


def choose(frame, action=None):
    menu = json.loads(frame["messages"][-1]["content"])["choices"]
    if action is not None:
        cold = {"A5": "pooled", "A7": "typed"}[action]
        return next(k for k in (cold, "joint", "hold") if k in menu)
    return next(k for k in ("typed", "pooled", "population", "guarded", "joint", "offset", "cautious", "envelope", "shift", "hold") if k in menu)


def read(directory, name):
    return [json.loads(line) for line in (directory/(name+".jsonl")).read_text().splitlines()]


def run(args):
    if args.worker:
        version, device = args.worker
        with TemporaryDirectory() as tmp:
            replay(args.data, version, args.output, Path(tmp), callback=lambda frame: choose(frame, args.action),
                   sparse=True, held_device=int(device), schedule=args.schedule)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    paired = {}
    results = {}
    for version in args.versions:
        errors, last = [], []
        for device in range(4):
            folder = args.output/f"{version}-{device}"
            subprocess.run([sys.executable, "-B", __file__, args.data, folder, args.schedule,
                            "--worker", version, str(device),
                            *(["--action", args.action] if args.action else [])], check=True)
            rounds = read(folder, "rounds")
            scores = read(folder, "scores")
            assert len(rounds) == 10 and [m["n"] for m in scores] == [5]*5
            assert all(r["state_saved"] and not r["fallback_reason"] for r in rounds)
            if args.action:
                assert rounds[0]["choice"] == args.action
                for r in rounds:
                    expected = args.action if r["signal"] == "init" else "A7"
                    assert r["choice"] == (expected if expected in r["allowed"] else "A8")
                last.append(read(folder, "last")[0]["rmse"])
            pair = (read(folder, "fold"), rounds[0]["parent_sha256"],
                    [(r["train_sha256"], r["validation_sha256"]) for r in rounds])
            if pair != paired.setdefault(device, pair):
                raise ValueError("unmatched initial model or releases")
            errors.append([m["rmse"] for m in scores])
        e = np.array(errors)
        results[version] = dict(per_device=errors, stages=np.sqrt((e**2).mean(0)).tolist(),
                                pooled=float(np.sqrt((e**2).mean())), worst=float(e.max()))
        if args.action:
            results[version].update(action=args.action, update="A7", final_per_device=last,
                                    final=float(np.sqrt(np.mean(np.square(last)))))
    (args.output/"paired.json").write_text(json.dumps(results, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("schedule", choices=("sparse", "early", "middle", "late"))
    cli.add_argument("--versions", nargs="+", choices=("v22", "v23", "v24", "v25", "v26", "v27", "v28"), default=("v22", "v23"))
    cli.add_argument("--action", choices=("A5", "A7"),
                     help="v25+ fixed cold choice (pooled or typed), then joint. Hold when unavailable.")
    cli.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = cli.parse_args()
    versions = [args.worker[0]] if args.worker else args.versions
    if args.action and not set(versions) <= {"v25", "v26", "v27", "v28"}:
        cli.error("--action requires --versions v25 or later")
    run(args)
