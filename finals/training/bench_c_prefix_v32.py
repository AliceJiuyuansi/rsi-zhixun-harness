"""Isolate C projection-read cost on paired ver32 SDK trajectories.

Build lora_ver32 first. Both trials extract the same verified release archive.
The control substitutes only the ver31 dataset reader inside its temporary copy.
"""
import argparse
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import replay_transfer as engine
from replay_c_v23 import choose, read


def run(data, device, reader):
    name = "src/baselines/data.py"
    archived = engine.ROOT/"variants/lora_ver31"/name

    class TrialZip(ZipFile):
        def extractall(self, path):
            super().extractall(path)
            if reader == "original":
                (path/name).write_bytes(archived.read_bytes())

    with TemporaryDirectory() as tmp, patch.object(engine, "ZipFile", TrialZip):
        out = Path(tmp)/"run"
        with redirect_stdout(io.StringIO()):
            engine.replay(data, "v32", out, Path(tmp), callback=lambda frame: choose(frame, "A1"),
                          sparse=True, held_device=device)
        rounds = read(out, "rounds")
        scores = read(out, "scores")+read(out, "last")
        if len(rounds) != 10 or len(scores) != 6 or rounds[0]["choice"] != "A1":
            raise ValueError("expected ten C rounds and six online prediction batches")
        if not all(r["state_saved"] and not r["fallback_reason"] for r in rounds):
            raise ValueError("unexpected fallback")
        cpu = [r.pop("cpu") for r in rounds]
        updates = [i for i, r in enumerate(rounds) if r["new_train"] and i % 2 == 0]
        if updates != [2, 4, 6, 8]:
            raise ValueError("release schedule changed")
        pred = sum(s["prediction_cpu"] for s in scores)
        for r in rounds:
            r.pop("cost_seconds")
            r.pop("state_bytes")  # Includes the serialized timing fields.
            for call in r["calls"]:
                call.pop("seconds")
        # Include source splits, all resolved actions, checkpoints and response digests.
        evidence = [rounds, read(out, "online"), read(out, "fold")]
        trace = sha256(json.dumps(evidence, sort_keys=True, allow_nan=False).encode()).hexdigest()
        return dict(device=device, reader=reader, archive=(out/"zip.sha256").read_text(),
                    data_sha256=sha256((Path(tmp)/name).read_bytes()).hexdigest(), trace=trace,
                    updates=sum(cpu[i] for i in updates), total=sum(cpu)+pred, rounds=cpu)


def paired(data):
    results = {"original": [], "prefix": []}
    for i in range(4):
        for reader in reversed(results) if i % 2 else results:
            cmd = [sys.executable, "-B", __file__, str(data), "--worker", str(i), reader]
            results[reader].append(json.loads(subprocess.check_output(cmd)))
        left, right = (rows[-1] for rows in results.values())
        if (left["archive"] != right["archive"] or left["trace"] != right["trace"]
                or left["data_sha256"] == right["data_sha256"]):
            raise ValueError("unpaired comparison")
    ratios = {k: [1-b[k]/a[k] for a, b in zip(*results.values(), strict=True)]
              for k in ("updates", "total")}
    return dict(paired_savings=ratios, medians={k: median(v) for k, v in ratios.items()},
                runs=results)


if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = cli.parse_args()
    report = run(args.data, int(args.worker[0]), args.worker[1]) if args.worker else paired(args.data)
    print(json.dumps(report, allow_nan=False, indent=2))
