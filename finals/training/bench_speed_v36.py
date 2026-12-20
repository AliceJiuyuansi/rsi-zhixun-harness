"""Pair ver35 and the exact A/B vibration paths using identical SDK releases.

By default only the three vibration modules change. --release compares both ZIPs. Model calls are scripted. Every
candidate is independently evaluated via the SDK's single-input JSONL protocol.
Run after building dist/lora_ver35.zip, with the public v4 datasets in DATA.
"""
import argparse
from hashlib import sha256
import io
import json
import math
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

FILES = ("src/baselines/data.py", "src/baselines/predict.py", "src/ims_v30.py")


def online_score(folder, validation, task, hashes, serve_predictions):
    """Score every public validation input, without batch features or row caches."""
    from contest_submission import predict
    labels = []

    def requests():
        with validation.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                labels.append(row["answer"])
                yield json.dumps(dict(task=task, inputs=row["inputs"])) + "\n"

    out = io.StringIO()
    with patch("contest_harness.predict.model_dir", return_value=folder):
        serve_predictions(predict, requests(), out)
    hashes.append(sha256(out.getvalue().encode()).hexdigest())
    predictions = [json.loads(line)["outputs"] for line in out.getvalue().splitlines()]
    if not labels or len(labels) != len(predictions):
        raise ValueError("incomplete validation")
    if task == "classification":
        pred = [max(values, key=lambda item: item["score"])["label"] for values in predictions]
        f = []
        for c in sorted(set(labels) | set(pred)):
            tp = sum(a == b == c for a, b in zip(labels, pred))
            f.append(2*tp/(labels.count(c) + pred.count(c)))
        return {"macro_f1": math.fsum(f)/len(f)}
    err = [row["value"]-y for row, y in zip(predictions, labels)]
    return {"rmse": math.sqrt(math.fsum(x*x for x in err)/len(err))}


def replay(data, folder, key, release=False):
    import replay_host as host
    from contest_harness import predict
    steps, scoring, validation, digests = [], [], [], []
    original = host.LocalRun.step, host.LocalRun.write, predict.serve_predictions

    def step(instance, callback):
        start = process_time()
        rec = original[0](instance, callback)
        steps.append(process_time()-start)
        return rec

    def write(instance, line):
        if '"candidate_request"' not in line:
            return original[1](instance, line)
        start = process_time()
        candidate, _ = instance.uploads[json.loads(line)["upload_id"]]

        def validate(model, path):
            return online_score(candidate, path, model.meta["task"], digests, original[2])

        with patch.object(host, "read_dataset", lambda path, *a, **kw: path), \
                patch.object(host, "metrics", validate):
            reply = original[1](instance, line)
        validation.append(process_time()-start)
        return reply

    def score(*a, **kw):
        start = process_time()
        value = original[2](*a, **kw)
        scoring.append(process_time()-start)
        return value

    def choose(frame):
        options = json.loads(frame["messages"][-1]["content"])["choices"]
        return next(k for k in ("balanced", "forward", "track", "hold") if k in options)

    with patch.object(host.LocalRun, "step", step), patch.object(host.LocalRun, "write", write), \
            patch.object(predict, "serve_predictions", score), patch.object(checks, "choose", choose):
        result = checks.replay(data, folder/key, key, 475 if key == "A" else 390)
    if len(steps) != 10 or len(scoring) != 5 or not digests:
        raise ValueError("incomplete replay")
    # Full ZIPs differ in telemetry, token caps and state upload strategy.
    # Compare physical actions, adoption, split identity and resulting weights.
    history = result
    if release:
        fields = ("round", "choice", "model_adopted", "outcome", "checkpoint",
                  "train_sha256", "validation_sha256", "completed_trial_steps")
        history = [{k: row[k] for k in fields} for row in result["rounds"]]
    history = json.dumps(history, sort_keys=True, allow_nan=False).encode()
    return dict(trace=sha256(history).hexdigest(), validation_predictions=digests,
                forward_predictions=result["predictions"], samples=result["samples"],
                adopted=[row["round"] for row in result["rounds"] if row["model_adopted"]],
                participant=sum(steps)-sum(validation), validation=sum(validation),
                forward=sum(scoring), total=sum(steps)+sum(scoring))


def run(data, arm, task, release=False):
    version = 36 if release and arm == "v36" else 35
    archive = checks.ROOT/f"dist/lora_ver{version}.zip"
    base = sha256(archive.read_bytes()).hexdigest()
    if f"{base}  {archive.name}" not in (checks.ROOT/"SHA256SUMS").read_text().splitlines():
        raise ValueError("incorrect release ZIP")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        with ZipFile(archive) as z:
            z.extractall(root)
        if arm == "v36" and not release:
            for name in FILES:
                (root/name).write_bytes((checks.ROOT/name).read_bytes())
        sys.path.insert(0, str(root/"src"))
        import baselines
        baselines.__path__.append(str(checks.ROOT/"src/baselines"))
        hashes = {k: sha256((root/k).read_bytes()).hexdigest() for k in FILES}
        return dict(base=base, modules=hashes, **replay(data, root, task, release))


def paired(args):
    rows = {"v35": [], "v36": []}
    reference = None
    for i in range(args.repeats):
        order = list(reversed(rows)) if i % 2 else list(rows)
        cmds = {arm: [sys.executable, "-B", __file__, args.data, "--task", args.task, "--arm", arm]+(["--release"] if args.release else [])
                for arm in order}
        if args.together:
            # Launch both in the caller's CPU affinity. Interleaving via the
            # OS on a single CPU helps expose long-term utilization changes.
            pending = {arm: subprocess.Popen(cmd, stdout=subprocess.PIPE) for arm, cmd in cmds.items()}
            out = {arm: p.communicate()[0] for arm, p in pending.items()}
            if any(p.returncode for p in pending.values()):
                raise ValueError("a paired worker failed")
        else:
            out = {arm: subprocess.check_output(cmd) for arm, cmd in cmds.items()}
        for arm in order:
            result = json.loads(out[arm])
            check = [result[k] for k in ("trace", "validation_predictions", "forward_predictions")]
            if reference is not None and reference != check:
                raise ValueError("decisions, checkpoints or predictions changed")
            reference = check
            rows[arm].append(result)
            print(args.task, i, arm, result["total"], flush=True, file=sys.stderr)
    keys = ("participant", "validation", "forward", "total")
    metrics = {arm: {k: median(r[k] for r in items) for k in keys} for arm, items in rows.items()}
    return dict(task=args.task, release=args.release, together=args.together, medians=metrics, runs=rows)


if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      BASELINE_CPU_THREADS="1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--task", choices=("A", "B"), required=True)
    parser.add_argument("--arm", choices=("v35", "v36"))
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--together", action="store_true",
                        help="interleave both processes on a single externally pinned logical CPU")
    parser.add_argument("--release", action="store_true", help="compare both shipped ZIPs")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("at least one pair required")
    print(json.dumps(run(args.data, args.arm, args.task, args.release) if args.arm else paired(args),
                     indent=2, allow_nan=False))
