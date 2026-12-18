"""Compare real paired Sampler decisions using train-only holdout losses."""
import argparse
import json
from pathlib import Path

import numpy as np


def compare(panel, run):
    rows = json.loads((panel/"meta.json").read_bytes())
    targets = {r["id"]: r for r in rows if r["split"] == "dev"}
    policies = {key: {i: key for i in targets} for key in ("A0", "A7")}
    policies["oracle"] = {i: r["label"] for i, r in targets.items()}
    for name in ("base", "reference", "sampler"):
        file = run/(name+".jsonl")
        if name == "reference" and not file.exists():
            continue
        decisions = list(map(json.loads, file.read_text().splitlines()))
        choices = {r["id"]: r["choice"] for r in decisions}
        if len(choices) != len(decisions) or choices.keys() != targets.keys():
            raise ValueError(f"incomplete pair set for {name}")
        if any(r["prompt"] != targets[r["id"]]["prompt"] for r in decisions):
            raise ValueError(f"mismatched prompt for {name}")
        policies[name] = choices
        print(name, "fallbacks", sum(bool(r["fallback"]) for r in decisions),
              "tokens", sum(r["input"]+r["output"] for r in decisions))
    for name, policy in policies.items():
        loss = [row["effective"][policy[i]] for i, row in targets.items()]
        decisive = [i for i, row in targets.items() if row["margin"] >= .1]
        correct = sum(policy[i] == targets[i]["label"] for i in decisive)
        print(name, "envelope", sum(k == "A7" for k in policy.values()),
              "wins", correct, "/", len(decisive), "equal-window RMSE", np.sqrt(np.mean(np.square(loss))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", type=Path)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    compare(args.panel, args.run)
