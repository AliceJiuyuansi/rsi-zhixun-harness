"""Finish only missing ver40 SDK trajectories in a stopped private replay."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from bench_random_v34 import archive, bench, inspect, sampler


def read(p):
    return json.loads(p.read_bytes())


def resume(args):
    run = args.weights.parent
    uri = sampler(args.weights)
    stamp = archive("40")
    jobs = []
    for name in ("extra_live", "live36"):
        folder = run/name
        manifest = read(folder/"manifest.json")
        assert manifest["policy"] == "live" and manifest["packages"]["v40"] == stamp
        for i, job in enumerate(manifest["jobs"]):
            trial = bench.folder(folder, job, "v40")
            if (trial/"calls.jsonl").exists():
                inspect(folder, job, "v40", stamp, None, uri)
                continue
            jobs.append((folder, i, trial, job))
    print(len(jobs), "missing, no existing receipts", flush=True)
    if not args.execute:
        return
    backup = run/"interrupted"/str(time.time_ns())
    backup.mkdir(parents=True)

    def finish(item):
        folder, i, trial, job = item
        log = trial.with_suffix(".log")
        if trial.exists():
            assert not (trial/"calls.jsonl").exists()
            trial.rename(backup/trial.name)
        if log.exists():
            log.rename(backup/log.name)
        cmd = [sys.executable, "-B", str(Path(__file__).with_name("bench_random_v34.py")),
               str(args.data), str(folder), "--candidate", "v40", "--worker", str(i),
               "--reference", str(args.reference), "--python", str(args.python),
               "--weights", str(args.weights), "--tokenizer", str(args.tokenizer), "--execute"]
        if folder.name == "extra_live":
            cmd += ["--group", "new", "--fresh"]
        with log.open("x") as stream:
            proc = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                proc.wait(timeout=args.start_timeout)
            except subprocess.TimeoutExpired:
                if not (trial/"calls.jsonl").exists() and proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=930)
        if proc.returncode:
            print("incomplete", trial.name, flush=True)
            return
        inspect(folder, job, "v40", stamp, None, uri)
        print("complete", trial.name, flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(finish, jobs))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "reference", "weights", "python", "tokenizer"):
        args.add_argument(name, type=Path)
    args.add_argument("--workers", type=int, default=3, choices=range(1, 6))
    args.add_argument("--start-timeout", type=int, default=60)
    args.add_argument("--execute", action="store_true", help="paid sampler calls for missing jobs")
    os.umask(0o077)
    resume(args.parse_args())
