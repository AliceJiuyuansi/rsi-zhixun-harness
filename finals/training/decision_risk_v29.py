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
    if sha256(data).hexdigest() != audit["sha256"] or audit["policy"] not in ("lora_ver29", "lora_ver30"):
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
        counterfactuals = []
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
            if n == 3 and audit["policy"] == "lora_ver30":
                # Match the deployed, post-veto outcomes for every one of
                # the legal fixed actions to this exact decision state.
                risk = row["effective"]
                eligible = max(risk.values())-min(risk.values()) > 1.e-7
                counterfactuals.append((choice["choice"], eligible, risk["A7"], risk["A0"], min(risk.values())))
        values = np.asarray(errors, dtype=float)
        if len(values) == 0 or not np.isfinite(values).all():
            raise ValueError("missing finite loss")
        score = np.sqrt(np.mean(values**2, axis=0))
        result[name] = dict(n=len(errors), choices=dict(counts), selected=float(score[0]),
                            label=float(score[1]), hold=float(score[2]))
        if counterfactuals:
            fixed = np.asarray([row[2:] for row in counterfactuals])
            j, o, best = np.sqrt(np.mean(fixed**2, axis=0))
            distinct = Counter(k for k, eligible, *_ in counterfactuals if eligible)
            result[name].update(joint=float(j), offset=float(o), oracle=float(best),
                                non_tie_choices=dict(distinct))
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
