"""Score real sampler decisions on the same held training-derived C prompts.

This is a frozen counterfactual comparison. A state can occur more than once
on the underlying fleet. These scores are not independent trajectory errors.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def evaluate(root):
    panel = root/"panel"
    data = (panel/"meta.json").read_bytes()
    audit = json.loads((panel/"audit.json").read_text())
    if sha256(data).hexdigest() != audit["sha256"] or audit["policy"] != "lora_ver29":
        raise ValueError("panel checksum or version mismatch")
    rows = {r["id"]: r for r in json.loads(data) if r["split"] == "dev" and r["task"] == "C"}
    runs = [folder for folder in root.iterdir() if (folder/"sampler.jsonl").is_file()]
    if len(runs) != 1:
        raise ValueError("expected one registered sampler per experiment directory")
    folder, = runs
    cfg = json.loads((folder/"config.json").read_text())
    weights = json.loads((folder/"weights.json").read_text())
    if cfg["source"] != audit["sha256"] or cfg["archive"] != audit["archive"]:
        raise ValueError("different source or archive")
    raw = [json.loads(line) for line in (folder/"sampler.jsonl").read_text().splitlines()]
    calls = {r["id"]: r for r in raw if r["task"] == "C"}
    if calls.keys() != rows.keys() or len(calls) != sum(r["task"] == "C" for r in raw):
        raise ValueError("missing or duplicate C inference")
    result = {}
    for n, name in ((3, "full_menu"), (2, "retry")):
        counts, errors = Counter(), []
        for key, row in rows.items():
            choice = calls[key]
            if (row["prompt"] != choice["prompt"] or choice["model"] != weights["uri"]
                    or row["label"] != choice["target"] or choice["choice"] not in row["effective"]
                    or row["obs"]["signal"] != "update" or len(row["obs"]["choices"]) not in (2, 3)):
                raise ValueError("unpaired call")
            if len(row["obs"]["choices"]) != n:
                continue
            counts[choice["choice"]] += 1
            errors.append([row["effective"][k] for k in (choice["choice"], row["label"], "A8")])
        values = np.asarray(errors, dtype=float)
        if len(values) == 0 or not np.isfinite(values).all():
            raise ValueError("missing finite loss")
        score = np.sqrt(np.mean(values**2, axis=0))
        result[name] = dict(n=len(errors), choices=dict(counts), selected=float(score[0]),
                            label=float(score[1]), hold=float(score[2]))
    signature = sha256(json.dumps(rows, sort_keys=True, allow_nan=False).encode()).hexdigest()
    return (audit["archive"], signature), folder.name, result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("experiments", nargs="+", type=Path)
    args = cli.parse_args()
    entries = [evaluate(root) for root in args.experiments]
    if len({pair for pair, _, _ in entries}) != 1 or len({k for _, k, _ in entries}) != len(entries):
        raise ValueError("unpaired experiments")
    print(json.dumps({name: result for _, name, result in entries}, allow_nan=False, indent=2))
