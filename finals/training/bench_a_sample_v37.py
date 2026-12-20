"""A. Compare full and stratified balanced fits plus the same scripted SDK replay."""
import argparse
import io
import json
import os
from pathlib import Path
from random import Random
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import process_time
from types import SimpleNamespace
from unittest.mock import patch

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BASELINE_CPU_THREADS"):
    os.environ[key] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))

import numpy as np
import a_fast
import a_sample_v37
from baselines.model import Model
from baselines.train import train_run
from contest_harness.predict import serve_predictions
from contest_submission import predict
from evidence import _classification
from replay_host import LocalRun
import signals


def run_once(source, starter, folder, split):
    paths = SimpleNamespace(train_path=source/"train.jsonl", validation_path=source/"validation.jsonl")
    start = process_time()
    train, val = split(starter, paths, folder)
    child = signals.fit(starter, train, signals.PLANS["A"]["A0"])
    elapsed = process_time()-start
    return dict(cpu_split_fit=elapsed, train_rows=len(train["y"]), validation_rows=len(val["y"]),
                sampling=train.get("sampling"), validation=signals.measure(child, val))


def choose(frame):
    choices = json.loads(frame["messages"][-1]["content"])["choices"]
    return "balanced" if "balanced" in choices else "hold"


def replay(folder, split, checkpoint, initial, validation, held):
    # Override either entry import so both arms run through the same harness.
    fit_rows = []

    def audited(*args):
        train, val = split(*args)
        fit_rows.append(len(train["y"]))
        return train, val

    folder.mkdir()
    train, val = folder/"train.jsonl", folder/"validation.jsonl"
    train.write_bytes(initial)
    val.write_bytes(validation)
    host = LocalRun(folder, "A", "scripted", checkpoint, train, val)
    classes = Model.load(checkpoint).meta["classes"]
    adopted, f1, labels, predictions = [], [], [], []
    start = process_time()
    with patch.object(a_fast, "splits", audited), patch.object(a_sample_v37, "splits", audited):
        for batch in np.array_split(np.arange(len(held)), 5):
            for _ in range(2):
                report = host.step(choose)["configuration"]
                if report["fallback_reason"] or len(host.queries) != 1 or len(host.candidates) > 1:
                    raise ValueError("unexpected replay action")
                if report["model_adopted"]:
                    adopted.append(report["round"])
            rows = [json.loads(held[i]) for i in batch]
            stream = (json.dumps(dict(task="classification", inputs=r["inputs"]))+"\n" for r in rows)
            out = io.StringIO()
            with patch("contest_harness.predict.model_dir", return_value=host.parent.parent):
                serve_predictions(predict, stream, out)
            outputs = [json.loads(line)["outputs"] for line in out.getvalue().splitlines()]
            if len(outputs) != len(batch):
                raise ValueError("incomplete predictions")
            y = [classes.index(r["answer"]) for r in rows]
            pred = [classes.index(max(values, key=lambda item: item["score"])["label"]) for values in outputs]
            f1.append(_classification(classes, np.array(y), np.array(pred))["macro_f1"])
            labels.extend(y)
            predictions.extend(pred)
            with train.open("ab") as t, val.open("ab") as v:
                for j, i in enumerate(batch):
                    (t if j % 5 else v).write(held[i])
    if not fit_rows or not adopted:
        raise ValueError("no A fit in replay")
    return dict(cpu_replay=process_time()-start, materialized=fit_rows, adopted=adopted,
                stage_f1=f1, metrics=_classification(classes, np.array(labels), np.array(predictions)))


def compare(data, checkpoints, repeats):
    source = data/"A/public"
    starter = Model.load(checkpoints/"fit-A/checkpoint.npz")
    methods = {"full": a_fast.splits, "sample": a_sample_v37.splits}
    results = {name: [] for name in methods}
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for i in range(repeats):
            for name in list(methods)[::(-1 if i % 2 else 1)]:
                results[name].append(run_once(source, starter, folder, methods[name]))
        rows = (source/"train.jsonl").read_bytes().splitlines(keepends=True)
        Random(23).shuffle(rows)
        initial, held = b"".join(rows[:-475]), rows[-475:]
        train = folder/"train.jsonl"
        train.write_bytes(initial)
        val = source/"validation.jsonl"
        train_run(str(data/"A/baselines/configs/A.json"), train, val, folder/"fit")
        arms = {}
        for name, split in methods.items():
            runs = results[name]
            arms[name] = dict(full=runs[0], median_split_fit=median(r["cpu_split_fit"] for r in runs),
                              replay=replay(folder/name, split, folder/"fit/checkpoint.npz",
                                            initial, val.read_bytes(), held))
        return arms


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(compare(args.data, args.checkpoints, args.repeats), indent=2, allow_nan=False))
