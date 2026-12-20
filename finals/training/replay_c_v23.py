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

COLD = {"A1": "lifetime", "A5": "pooled", "A7": "typed", "A3": "pulse", "A4": "range", "A6": "dynamic"}


def choose(frame, action=None):
    menu = json.loads(frame["messages"][-1]["content"])["choices"]
    if action is not None:
        cold = COLD[action]
        return next(k for k in (cold, "carry" if action == "A1" else "joint", "hold") if k in menu)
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
    for version, action in zip(args.versions, args.actions, strict=True):
        errors, last = [], []
        for device in range(4):
            folder = args.output/f"{version}-{device}"
            subprocess.run([sys.executable, "-B", __file__, args.data, folder, args.schedule,
                            "--worker", version, str(device),
                            *(["--action", action] if action else [])], check=True)
            rounds = read(folder, "rounds")
            scores = read(folder, "scores")
            assert len(rounds) == 10 and [m["n"] for m in scores] == [5]*5
            assert all(r["state_saved"] and not r["fallback_reason"] for r in rounds)
            if action:
                assert rounds[0]["choice"] == action
                for r in rounds:
                    expected = action if r["signal"] == "init" else ("A1" if action == "A1" else "A7")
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
        if action:
            results[version].update(action=action, update="A1" if action == "A1" else "A7", final_per_device=last,
                                    final=float(np.sqrt(np.mean(np.square(last)))))
    (args.output/"paired.json").write_text(json.dumps(results, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("schedule", choices=("sparse", "early", "middle", "late"))
    cli.add_argument("--versions", nargs="+", choices=("v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33"), default=("v22", "v23"))
    fixed = cli.add_mutually_exclusive_group()
    fixed.add_argument("--action", choices=COLD, help="One fixed cold choice for all releases, then joint.")
    fixed.add_argument("--actions", choices=COLD, nargs="+",
                       help="One cold choice per release in --versions order, e.g. A5 A3 for v28 v29.")
    cli.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = cli.parse_args()
    versions = [args.worker[0]] if args.worker else args.versions
    if args.actions and (args.worker or len(args.actions) != len(versions)):
        cli.error("--actions must match --versions in the main process")
    args.actions = args.actions or [args.action]*len(versions)
    if len(set(versions)) != len(versions):
        cli.error("duplicate version")
    if any(a == "A1" and v not in ("v32", "v33") for v, a in zip(versions, args.actions)):
        cli.error("lifetime requires v32 or newer")
    if any(a == "A6" and v not in ("v30", "v31", "v32", "v33") for v, a in zip(versions, args.actions)):
        cli.error("dynamic requires v30")
    if any(a in ("A3", "A4") and v not in ("v29", "v30", "v31", "v32", "v33") for v, a in zip(versions, args.actions)):
        cli.error("pulse and range require v29 or newer")
    if any(args.actions) and not set(versions) <= {"v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33"}:
        cli.error("--action requires --versions v25 or later")
    run(args)
