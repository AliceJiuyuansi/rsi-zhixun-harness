"""Paired sparse C replays. Keep the release ZIP and all artifacts unchanged.

A teacher arm executes the same ver32 policy with the previous numerical
kernels inside a temporary extraction. Run one child process per arm.
"""
import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import resource
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import replay_transfer as engine
from replay_c_v23 import choose, read


def run(data, device, mode):
    class TrialZip(ZipFile):
        def extractall(self, path):
            super().extractall(path)
            if mode == "teacher":
                for name in ("baselines/predict.py", "flight.py", "sysid_v30.py"):
                    (path/"src"/name).write_bytes((engine.ROOT/"variants/lora_ver31/src"/name).read_bytes())
                head = path/"src/device_state.py"
                code = head.read_text()
                marker = 'h["student"] = distill_v32.fit(child, train, groups)'
                if code.count(marker) != 1:
                    raise ValueError("student fit changed, update this control")
                head.write_text(code.replace(marker, 'pass'))

    policy, action = ("v31", "A6") if mode == "incumbent" else ("v32", "A1")
    with TemporaryDirectory() as tmp, patch.object(engine, "ZipFile", TrialZip):
        out = Path(tmp)/"run"
        with redirect_stdout(io.StringIO()):
            engine.replay(data, policy, out, Path(tmp),
                          callback=lambda f: choose(f, action), sparse=True,
                          held_device=device, online_v31=True)
        rounds, scores = read(out, "rounds"), read(out, "scores")
        final = read(out, "last")[0]
        if len(rounds) != 10 or len(scores) != 5 or rounds[0]["choice"] != action:
            raise ValueError("incomplete lifetime trajectory")
        cpu = sum(r["cpu"] for r in rounds)
        pred = sum(s["prediction_cpu"] for s in [*scores, final])
        return dict(mode=mode, device=device, sha256=(out/"zip.sha256").read_text(),
                    parent=rounds[0]["parent_sha256"], fold=read(out, "fold"),
                    choices=[(r["choice"], r["outcome"]) for r in rounds],
                    stages=[r["rmse"] for r in scores], final=final["rmse"],
                    max_prediction_delta=max(r["max_abs_delta"] for r in [*scores, final]),
                    cpu_rounds=cpu, cpu_prediction=pred, total=cpu+pred,
                    peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def paired(data, incumbent=False):
    results = {"incumbent" if incumbent else "teacher": [], "student": []}
    for i in range(4):
        for arm in reversed(results) if i % 2 else results:
            cmd = [sys.executable, "-B", __file__, str(data), "--worker", str(i), arm]
            results[arm].append(json.loads(subprocess.check_output(cmd)))
            print(i, arm, file=sys.stderr, flush=True)
    cols = ("cpu_rounds", "cpu_prediction", "total", "peak_rss_kib")
    stats = {key: {name: median(row[name] for row in group) for name in cols}
             for key, group in results.items()}
    keys = ("parent", "fold") if incumbent else ("parent", "fold", "choices", "sha256")
    for a, b in zip(*results.values(), strict=True):
        if any(a[k] != b[k] for k in keys):
            raise ValueError("unpaired C trajectories")
    paired_delta = {k: median(b[k]/a[k]-1. for a, b in zip(*results.values(), strict=True))
                    for k in cols}
    return dict(medians=stats, runs=results, paired_delta=paired_delta)


if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--incumbent", action="store_true", help="Compare release ZIPs instead of isolating distillation.")
    p.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = p.parse_args()
    result = run(args.data, int(args.worker[0]), args.worker[1]) if args.worker else paired(args.data, args.incumbent)
    print(json.dumps(result, allow_nan=False, indent=2))
