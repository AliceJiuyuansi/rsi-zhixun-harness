"""Measure a repeated SDK round in a fresh process, with explicit simulated call latency.

All actions are scripted locally. No external model is called. CPU includes the
participant Python startup, excludes the parent host and its verification.
"""
import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from unittest.mock import patch
from zipfile import ZipFile

from state_check_v36 import state_ok

ROOT = Path(__file__).resolve().parents[1]
CHILD = """
import sys
from pathlib import Path
from contest_harness.round import Round
import contest_submission
rnd = Round.start()
rnd.parent.root = Path(sys.argv[1])
contest_submission.train(rnd)
"""


def cpu():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime+r.ru_stime


def measure(data, checkpoints, extracted, key, delay, repeats):
    from replay_host import LocalRun, contest_submission
    work = extracted/key
    work.mkdir()
    files = data/key/"public"
    host = LocalRun(work, key, "offline", checkpoints/("fit-"+key)/"checkpoint.npz",
                    files/"train.jsonl", files/"validation.jsonl")

    def choose(frame):
        options = json.loads(frame["messages"][-1]["content"])["choices"]
        if options == ["hold"]:
            time.sleep(delay)
            return "hold"
        return dict(A="balanced", B="forward", C="lifetime")[key]

    first = host.step(choose)["configuration"]
    if first["outcome"] != "adopt":
        raise ValueError("expected an adopted public starting point")
    initial = host.parent.read_bytes()
    before = host.state
    rows = []
    # Let the real SDK communicate over pipes with the replay host.
    def launch(frame):
        start = cpu()
        wall = time.monotonic()
        with subprocess.Popen([sys.executable, "-B", "-c", CHILD, str(host.parent.parent)],
                              cwd=extracted/"src", env=dict(os.environ, CONTEST_WORK=str(work)), text=True, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE) as proc:
            proc.stdin.write(json.dumps(frame, allow_nan=False)+"\n")
            proc.stdin.flush()
            for line in proc.stdout:
                host.write(line)
                proc.stdin.write(host.readline())
                proc.stdin.flush()
        if proc.returncode or host.pending is not None:
            raise RuntimeError("incomplete SDK exchange")
        return cpu()-start, time.monotonic()-wall

    for _ in range(repeats):
        taken = []
        def start(reader, writer):
            frame = json.loads(reader.readline())
            taken.append(launch(frame))
            # The replay wrapper still sets a local parent root.
            from types import SimpleNamespace
            return SimpleNamespace(parent=SimpleNamespace())
        with patch("replay_host.Round.start", start), patch.object(contest_submission, "train", lambda rnd: None):
            rec = host.step(choose)["configuration"]
        call, = rec["calls"]
        assert state_ok(rec) and rec["outcome"] == "hold" and call["raw"] == "hold"
        assert rec["parent_id"] == rec["selected_id"] and not host.candidates
        assert host.parent.read_bytes() == initial
        if rec.get("state_reused"):
            assert before == host.state and not rec["state_saved"]
        rows.append(dict(cpu=taken[0][0], elapsed=taken[0][1], model_elapsed=call["seconds"],
                         model_cpu=call.get("cpu_seconds"), reused=bool(rec.get("state_reused")),
                         state_upload=rec["state_saved"], max_tokens=host.queries[0]["max_tokens"]))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("checkpoints", type=Path)
    ap.add_argument("version", type=int)
    ap.add_argument("--delay", type=float, default=.1)
    ap.add_argument("--repeats", type=int, choices=range(1, 10), default=3)
    ap.add_argument("--tasks", default="ABC")
    args = ap.parse_args()
    for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BASELINE_CPU_THREADS"):
        os.environ[var] = "1"
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        with ZipFile(ROOT/"dist"/f"lora_ver{args.version}.zip") as archive:
            archive.extractall(tmp)
        sys.path.insert(0, str(tmp/"src"))
        import baselines
        baselines.__path__.append(str(ROOT/"src/baselines"))
        print(json.dumps({k: measure(args.data.resolve(), args.checkpoints.resolve(), tmp,
                                     k, args.delay, args.repeats) for k in args.tasks}, allow_nan=False))
