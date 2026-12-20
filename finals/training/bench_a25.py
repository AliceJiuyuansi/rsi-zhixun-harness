"""Replay pinned A releases and optionally verify B with offline SDK replies.

One process per archive. Time the ten host.step calls only. Report cumulative
state-file sizes separately from candidate uploads and official resource scores.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import process_time
from unittest.mock import patch
from zipfile import ZipFile

import check_ab_v23 as checks

VERSIONS = ("lora_ver24", "lora_ver25")


def worker(data, version, include_b):
    archive = checks.ROOT/"dist"/(version+".zip")
    checksum = sha256(archive.read_bytes()).hexdigest()
    if f"{checksum}  {archive.name}" not in (checks.ROOT/"SHA256SUMS").read_text().splitlines():
        raise ValueError("release checksum mismatch")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        with ZipFile(archive) as source:
            source.extractall(root)
        sys.path.insert(0, str(root/"src"))
        import baselines
        baselines.__path__.append(str(checks.ROOT/"src/baselines"))
        from replay_host import LocalRun
        from decision import VERSION
        assert VERSION == version
        timings, sizes, appended = [], [], []
        original = LocalRun.step

        def timed(host, callback):
            start = process_time()
            result = original(host, callback)
            timings.append(process_time()-start)
            sizes.append(sum(p.stat().st_size for p in host.state.rglob("*") if p.is_file()))
            appended.append(result["configuration"].get("appended_validation"))
            return result

        def choose(frame):
            menu = json.loads(frame["messages"][-1]["content"])["choices"]
            return "balanced" if "balanced" in menu else "hold"

        with patch.object(LocalRun, "step", timed), patch.object(checks, "choose", choose):
            a = checks.replay(data, root/"A", "A", 475)
        assert len(timings) == 10
        for row in a["rounds"]:
            for k in ("reused_measurement", "cache_hits", "appended_validation"):
                row.pop(k, None)
        # Keep the complete serialized decisions, model digests, sampler inputs
        # and all prediction hashes in the equality check, excluding only cache
        # accounting, version and timing. No raw records leave this process.
        def digest(obj):
            return sha256(json.dumps(obj, allow_nan=False, sort_keys=True).encode()).hexdigest()
        result = dict(archive=checksum, A=digest(a), samples=a["samples"],
                      steps=sum(r["completed_trial_steps"] for r in a["rounds"]),
                      calls=sum(len(r["calls"]) for r in a["rounds"]),
                      adopted=[r["round"] for r in a["rounds"] if r["model_adopted"]],
                      cpu=sum(timings), after_first=sum(timings[1:]), first=timings[0],
                      state_bytes=sum(sizes), added_validation=appended)
        if include_b:
            result["B"] = digest(checks.replay(data, root/"B", "B", 390))
        return result


def benchmark(args):
    versions = args.versions
    runs = {key: [] for key in versions}
    for index in range(args.repeats):
        for key in versions if index % 2 == 0 else versions[::-1]:
            cmd = [sys.executable, "-B", __file__, args.data, "--worker", key]
            if args.include_b and index == 0:
                cmd.append("--include-b")
            runs[key].append(json.loads(subprocess.check_output(cmd)))
        left, right = (runs[key][-1] for key in versions)
        assert left["A"] == right["A"] and left["calls"] == right["calls"] == 10
        if args.include_b and index == 0:
            assert left["B"] == right["B"]
    keys = ("cpu", "first", "after_first", "state_bytes")
    summary = {v: {k: median(x[k] for x in trials) for k in keys} for v, trials in runs.items()}
    return dict(medians=summary, paired_replays=runs)


if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    allowed = (*VERSIONS, "lora_ver26", "lora_ver27", "lora_ver28", "lora_ver29", "lora_ver30")
    cli.add_argument("--versions", nargs=2, default=VERSIONS, choices=allowed)
    cli.add_argument("--worker", choices=allowed, help=argparse.SUPPRESS)
    cli.add_argument("--include-b", action="store_true")
    cli.add_argument("--repeats", type=int, default=3)
    args = cli.parse_args()
    if args.repeats < 1:
        cli.error("at least one repetition required")
    result = worker(args.data, args.worker, args.include_b) if args.worker else benchmark(args)
    print(json.dumps(result, indent=2, allow_nan=False))
