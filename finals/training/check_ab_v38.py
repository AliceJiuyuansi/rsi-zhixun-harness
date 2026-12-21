"""Replay R7 and v38 with the same scripted SDK replies on A and B.

Run from finals with: python -B training/check_ab_v38.py DATA PATH/TO/R7.zip
The reference file can have any name. The replay never contacts a sampler.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

from freeze_ab_v38 import R7_ZIP, V38, release_sha


def replay(data, archive):
    runner = Path(__file__).with_name("check_ab_v23.py")
    # Reuse the public-training holdout schedule and SDK contract checks.
    # Each subprocess imports exactly one ZIP, with its own starter fits.
    command = [sys.executable, "-B", runner, data, "--single", archive]
    result = json.loads(subprocess.check_output(command))
    for task in "AB":
        for row in result[task]["rounds"]:
            # The shared worker has already removed cost_seconds, call
            # seconds and non-v36 policy names. Preserve all other fields.
            for k in ("policy", "cpu_seconds", "elapsed_before_finish", "phase_wall_cpu"):
                row.pop(k, None)
            call, = row["calls"]
            call.pop("cpu_seconds", None)
    return result


def compare(data, reference, archive):
    if sha256(reference.read_bytes()).hexdigest() != R7_ZIP:
        raise ValueError("R7 archive mismatch")
    summary = dict(reference=R7_ZIP, archive=release_sha(archive), scripted=True)
    left, right = replay(data, reference), replay(data, archive)
    for task in "AB":
        a, b = left[task], right[task]
        for i, (x, y) in enumerate(zip(a["rounds"], b["rounds"], strict=True), 1):
            if x != y:
                fields = sorted(k for k in x.keys() | y.keys()
                                if k not in x or k not in y or x[k] != y[k])
                raise AssertionError(f"{task} round {i} differs in {fields}")
        if a != b or len(a["rounds"]) != 10 or len(a["predictions"]) != 5:
            raise AssertionError(f"{task} incomplete trace or SDK prediction mismatch")
        summary[task] = dict(rounds=10, samples=a["samples"], predictions=a["predictions"],
                             adopted=[r["round"] for r in a["rounds"] if r["model_adopted"]])
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--archive", type=Path, default=V38)
    args = parser.parse_args()
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      BASELINE_CPU_THREADS="1", PYTHONHASHSEED="0")
    os.umask(0o077)
    compare(args.data, args.reference, args.archive)
