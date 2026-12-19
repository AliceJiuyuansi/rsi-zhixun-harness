"""Compare pinned C releases. Inputs stay private; emit counts and metrics only."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from audit_folds_v22 import audit
from replay_transfer import ROOT
from robust_v21 import FOLDS, summarize


def rows(path):
    return list(map(json.loads, path.read_text().splitlines()))


def stress(old, new, seeds):
    result = {}
    reference = None
    for v, folder in ((25, old), (26, new)):
        data = [item for seed in seeds for item in rows(folder/f"stress-{seed}-{v}.jsonl")]
        keys = {(tuple(r["held"]), r["schedule"], r["seed"]): r["pair"] for r in data}
        expected = {(unit, f"block_{i}", seed) for unit in FOLDS for i in range(12) for seed in seeds}
        if len(keys) != len(data) or keys.keys() != expected or (reference and keys != reference):
            raise ValueError("missing, duplicate or unmatched stress schedules")
        reference = keys
        sums = (ROOT/"SHA256SUMS").read_text().splitlines()
        if not all(r["action"] == r["update"] == "A7" and r["version"] == f"lora_ver{v}"
                   and f"{r['sha256']}  lora_ver{v}.zip" in sums for r in data):
            raise ValueError("unexpected stress policy")
        result[v] = {group: summarize([r for r in data if r["group"] == group])
                     for group in ("single", "mixed")}
    return result


def compare(old, new, weights, prefix):
    # Both sampler runs and the fixed-action controls must start identically.
    result, reference, fixed = {}, {}, {}
    for v, folder in ((25, old), (26, new)):
        for mode in ("native", "live", "sdk-sparse"):
            group = folder/((prefix if v == 25 and mode != "sdk-sparse" else "")+mode)
            if mode != "sdk-sparse":
                result[f"{mode}-{v}"] = audit(group, weights, versions=(v,))[f"lora_ver{v}"]
            else:
                result[f"fixed-{v}"] = json.loads((group/"paired.json").read_text())[f"v{v}"]
            changes, layers, cpu, state = [], Counter(), [], []
            for i in range(4):
                path = group/f"v{v}-{i}"
                if mode != "sdk-sparse":
                    path /= "sdk"
                rounds = rows(path/"rounds.jsonl")
                pair = (rows(path/"fold.jsonl"), rounds[0]["parent_sha256"],
                        [(r["train_sha256"], r["validation_sha256"]) for r in rounds])
                if pair != reference.setdefault(i, pair) or len(rounds) != 10:
                    raise ValueError("unpaired release or parent")
                if v == 26 and mode == "native":
                    fixed[i] = rounds
                if mode == "sdk-sparse" and v == 26:
                    for r, other in zip(rounds, fixed[i], strict=True):
                        if r["choice"] != other["choice"]:
                            changes.append(dict(fold=i, decision=r["round"], fixed=r["choice"],
                                                native=other["choice"],
                                                same_parent=r["parent_sha256"] == other["parent_sha256"],
                                                same_prompt=r["calls"][0]["observation"] ==
                                                other["calls"][0]["observation"]))
                cpu.append(sum(r["cpu"] for r in rounds))
                state.append(sum(r["state_bytes"] for r in rounds))
                for r in rounds:
                    if r["model_adopted"]:
                        item = r["results"][r["choice"]]
                        kind = ("local" if item.get("region") else "limit" if item.get("limit_only")
                                else "bounded" if item.get("low_wear") else item["update_kind"])
                        layers[kind] += 1
            result[f"usage-{mode}-{v}"] = dict(layers=layers, mean_cpu=float(np.mean(cpu)),
                                                mean_state_bytes=float(np.mean(state)))
            if mode == "sdk-sparse" and v == 26:
                result["decision_changes"] = changes
    return result


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("old", "new", "weights"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--old-prefix", default="")
    args = parser.parse_args()
    data = compare(args.old, args.new, args.weights, args.old_prefix)
    data["development"] = stress(args.old, args.new, range(41825, 41830))
    data["additional"] = stress(args.new, args.new, (62361, 62362))
    print(json.dumps(data, allow_nan=False, indent=2))
