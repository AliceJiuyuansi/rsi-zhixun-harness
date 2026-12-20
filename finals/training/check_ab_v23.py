"""Compare two A and B ZIPs in fresh SDK processes with scripted sampler replies.

Run python training/check_ab_v23.py DATA [--dist dist] from finals after building both archives.
Only training rows enter the fit or the five forward test batches. Public validation is audit-only.
"""
from state_check_v36 import state_ok
import argparse
from copy import deepcopy
from hashlib import sha256
import io
import json
import os
from pathlib import Path
from random import Random
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]


def choose(frame):
    menu = json.loads(frame["messages"][-1]["content"])["choices"]
    return next(k for k in ("light", "forward", "track", "shrink", "hold") if k in menu)


def replay(data, work, key, size):
    from baselines.model import checkpoint_digest
    from baselines.train import train_run
    from contest_harness.predict import serve_predictions
    from contest_submission import predict
    from replay_host import LocalRun

    work.mkdir()
    source = data/key/"public"
    records = (source/"train.jsonl").read_bytes().splitlines(keepends=True)
    if key == "A":
        Random(23).shuffle(records)
    train, val = work/"train.jsonl", work/"validation.jsonl"
    train.write_bytes(b"".join(records[:-size]))
    val.write_bytes((source/"validation.jsonl").read_bytes())
    cfg = data/key/"baselines/configs"/(key+".json")
    train_run(str(cfg), train, val, work/"fit")
    host = LocalRun(work, key, "scripted", work/"fit/checkpoint.npz", train, val)
    rounds, predictions = [], []
    width = size//5
    task = "classification" if key == "A" else "regression"
    for start in range(len(records)-size, len(records), width):
        batch = records[start:start+width]
        for _ in range(2):
            rec = deepcopy(host.step(choose)["configuration"])
            assert state_ok(rec) and not rec["fallback_reason"]
            assert len(host.queries) == len(rec["calls"]) == 1 and len(host.candidates) <= 1
            # Ignore only version and timing. Keep sampler requests, resolved specs,
            # training/validation summaries, rejections, steps and candidate digests.
            if rec["policy"] != "lora_ver36":
                del rec["policy"]
            del rec["cost_seconds"], rec["calls"][0]["seconds"]
            rec.update(request=host.queries[0], checkpoint=checkpoint_digest(host.parent))
            rounds.append(rec)
        lines = (json.dumps(dict(task=task, inputs=json.loads(row)["inputs"]))+"\n" for row in batch)
        out = io.StringIO()
        with patch("contest_harness.predict.model_dir", return_value=host.parent.parent):
            serve_predictions(predict, lines, out)
        outputs = out.getvalue().splitlines()
        assert len(outputs) == width and len(set(outputs)) > 1
        predictions.append(sha256(out.getvalue().encode()).hexdigest())
        # Release only already scored examples, reserving one in five for validation.
        with train.open("ab") as t, val.open("ab") as v:
            for i, row in enumerate(batch):
                (t if i % 5 else v).write(row)
    assert len(rounds) == 10 and rounds[0]["model_adopted"]
    if key == "B":
        assert any(r["new_train"] and r["completed_trial_steps"] for r in rounds)
    return dict(rounds=rounds, predictions=predictions, samples=size)


def worker(archive, data):
    with TemporaryDirectory() as folder:
        root = Path(folder)
        with ZipFile(archive) as z:
            z.extractall(root)
        sys.path.insert(0, str(root/"src"))
        import baselines
        baselines.__path__.append(str(ROOT/"src/baselines"))  # Offline starter trainer only.
        return {k: replay(data, root/k, k, n) for k, n in (("A", 475), ("B", 390))}


def compare(data, dist, versions=(22, 23)):
    traces = []
    for v in versions:
        archive = dist/f"lora_ver{v}.zip"
        digest = sha256(archive.read_bytes()).hexdigest()
        if f"{digest}  {archive.name}" not in (ROOT/"SHA256SUMS").read_text().splitlines():
            raise ValueError(f"unknown release digest for {archive.name}")
        cmd = [sys.executable, "-B", __file__, data, "--single", archive]
        traces.append(json.loads(subprocess.check_output(cmd)))
        print(archive.name, digest, flush=True)
    for key in "AB":
        a, b = (t[key] for t in traces)
        for i, (x, y) in enumerate(zip(a["rounds"], b["rounds"], strict=True), 1):
            if 36 in versions:
                # Compare effective actions and checkpoints. The unchanged mount
                # reports zero new rows instead of repeating the last release.
                x, y = deepcopy(x), deepcopy(y)
                for r in (x, y):
                    if r.get("state_reused"):
                        assert state_ok(r) and not r.get("new_train") and not r.get("new_validation")
                    for field in ("policy", "elapsed_before_finish", "cpu_seconds",
                                  "phase_wall_cpu", "state_saved", "state_reused"):
                        r.pop(field, None)
                    call, = r["calls"]
                    call.pop("cpu_seconds", None)
                    cap = call.pop("max_tokens", r["request"]["max_tokens"])
                    assert cap == r["request"]["max_tokens"]
                    if r["allowed"] == ["A8"]:
                        r["request"].pop("max_tokens")
                        if r["reused_measurement"]:
                            r.pop("new_train", None)
                            r.pop("new_validation", None)
            if x != y:
                fields = sorted(k for k in x.keys() | y.keys() if k not in x or k not in y or x[k] != y[k])
                raise AssertionError(f"{key} round {i} differs in {fields}")
        if a["predictions"] != b["predictions"]:
            raise AssertionError(f"{key} SDK predictions differ")
        adopted = [r["round"] for r in a["rounds"] if r["model_adopted"]]
        print(key, "10 matching decisions, adopted", adopted, "identical SDK predictions", a["samples"])


if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--dist", type=Path, default=ROOT/"dist")
    parser.add_argument("--single", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--versions", type=int, nargs=2, default=(22, 23))
    args = parser.parse_args()
    if args.single:
        print(json.dumps(worker(args.single, args.data), allow_nan=False))
    else:
        compare(args.data, args.dist, args.versions)
