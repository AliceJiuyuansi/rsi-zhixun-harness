"""Measure B's deployed forecasts and retention from the exact recorded SDK replies."""
from argparse import ArgumentParser
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

import check_ab_v23 as checks


def errors(residuals):
    return dict(n=len(residuals), rmse=float(np.sqrt(np.mean(residuals**2))),
                mae=float(np.mean(np.abs(residuals))), bias=float(residuals.mean()))


def run(args, tmp):
    data = args.data
    reference = json.loads((args.ab/"private.json").read_bytes())["B"]
    summary = json.loads((args.ab/"summary.json").read_bytes())
    archive = checks.ROOT/"dist"/f"lora_ver{args.version}.zip"
    digest = sha256(archive.read_bytes()).hexdigest()
    if (f"{digest}  {archive.name}" not in (checks.ROOT/"SHA256SUMS").read_text().splitlines()
            or summary["archive"] != digest):
        raise ValueError("wrong package for recorded trace")
    with ZipFile(archive) as z:
        z.extractall(tmp)
    sys.path.insert(0, str(tmp/"src"))
    import baselines
    baselines.__path__.append(str(checks.ROOT/"src/baselines"))
    from baselines.model import checkpoint_digest
    from contest_harness.predict import serve_predictions
    from contest_submission import predict
    from replay_host import LocalRun

    records = iter(reference["rounds"])
    checkpoints = []

    def choose(request):
        r = next(records)
        if r["request"] != request:
            raise ValueError("recorded reply is for a different request")
        return r["calls"][0]["raw"]

    step = LocalRun.step

    def save(host, cb):
        r = step(host, cb)
        if host.index % 2 == 0:
            checkpoints.append((host.parent, checkpoint_digest(host.parent)))
        return r

    with patch.object(checks, "choose", choose), patch.object(LocalRun, "step", save):
        replayed = checks.replay(data, tmp/"B", "B", 390)
    if replayed != reference:
        raise ValueError("SDK decisions or outputs differ from live run")
    # Reopen the five checkpoints only after all decisions have completed.
    # Scores below have no route back to training, the selector or acceptance.
    raw = (data/"B/public/train.jsonl").read_bytes().splitlines()[-390:]
    truth = np.array([json.loads(row)["answer"] for row in raw])
    requests = [json.dumps(dict(task="regression", inputs=json.loads(row)["inputs"]))+"\n" for row in raw]
    blocks = np.arange(len(raw)).reshape(5, 78)
    matrix, scores, cache = [], [], {}
    for stage, (checkpoint, key) in enumerate(checkpoints):
        if checkpoint_digest(checkpoint) != key:
            raise ValueError("checkpoint overwritten")
        if key not in cache:
            out = io.StringIO()
            with patch("contest_harness.predict.model_dir", return_value=checkpoint.parent):
                serve_predictions(predict, requests, out)
            results = out.getvalue().splitlines(keepends=True)
            if len(results) != len(raw):
                raise ValueError("incomplete B predictions")
            parsed = np.array([json.loads(row)["outputs"]["value"] for row in results])
            cache[key] = parsed-truth, results
        delta, outputs = cache[key]
        target = blocks[stage]
        actual = sha256("".join(outputs[i] for i in target).encode()).hexdigest()
        if reference["predictions"][stage] != actual:
            raise ValueError("SDK B prediction digest mismatch")
        scores.append(delta[target])
        matrix.append(dict(stage=stage+1, by_block=[errors(delta[ix]) for ix in blocks],
                           held=[errors(delta[ix[::5]]) for ix in blocks],
                           all_rows=errors(delta)))
    observed = np.concatenate(scores)
    if len(checkpoints) != 5 or not np.isfinite(observed).all():
        raise ValueError("expected five valid B stages")
    stages = [errors(d)["rmse"] for d in scores]
    return dict(archive=digest, stages=stages, worst=max(stages), online=errors(observed),
                final=matrix[-1]["all_rows"], replay=matrix)


if __name__ == "__main__":
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("ab", type=Path, help="private output from live_ab_v25.py")
    cli.add_argument("--version", type=int, choices=(30, 31, 32), default=31)
    args = cli.parse_args()
    with TemporaryDirectory() as folder:
        print(json.dumps(run(args, Path(folder)), indent=2, allow_nan=False))
