"""Shrink uncertain first-release supervision towards the fleet action.

Use train-role counterfactuals only. Never relabel development or A/B rows.
The within-device standard error is a scale estimate, not an independent
sample confidence bound for a population with three source engines.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from panel_v36 import selector


def cell(r):
    return "-".join(r["obs"]["control"]["regime38"][1:])


def build(source, out):
    def load(name):
        return json.loads((source/name).read_bytes())

    meta = load("audit.json")
    rows = load("meta.json")
    assert meta["policy"] == "lora_ver40"
    assert sha256((source/"meta.json").read_bytes()).hexdigest() == meta["sha256"]
    blocks = defaultdict(lambda: defaultdict(list))
    for r in load("book.json"):
        e = r["effective"]
        if r["split"] != "train" or r["obs"].get("failed") or "A15" not in e:
            continue
        owner = r["id"].split("-")[1]
        assert int(owner) != meta["held_out"]
        blocks[cell(r)][owner].append(float(np.clip(e["A15"]-e["A14"], -2., 2.)))
    groups = {}
    for name, devices in blocks.items():
        assert len(devices) == 3 and all(len(v) > 1 for v in devices.values())
        effect = np.mean([np.mean(v) for v in devices.values()])
        noise = np.sqrt(sum(np.var(v, ddof=1)/len(v) for v in devices.values()))/len(devices)
        groups[name] = dict(effect=float(effect), noise=float(noise))
    fleet = np.mean([g["effect"] for g in groups.values()])
    default = "A15" if fleet < 0 else "A14"
    changed = 0
    for r in rows:
        e = r.get("effective", {})
        if (r["split"] != "train" or r["task"] != "C" or r["obs"].get("failed")
                or "A15" not in e or r["label"] not in ("A14", "A15")):
            continue
        g = groups[cell(r)]
        if abs(g["effect"]) >= g["noise"] or r["label"] == default:
            continue
        # Keep an exception when the local paired loss justifies it.
        if e[default] <= e[r["label"]]+g["noise"] and e[default] < e["A8"]-1.e-7:
            r["label"] = default
            changed += 1
    assert changed > 0
    data = (selector.dump(rows)+"\n").encode()
    meta.update(sha256=sha256(data).hexdigest(), prior_panel=meta["sha256"],
                targets=Counter(r["obs"]["signal"]+"-"+r["label"] for r in rows
                                if r["task"] == "C" and r["split"] == "train"))
    teacher = dict(groups=groups, default=default, changed=changed)
    out.mkdir(exist_ok=False)
    (out/"meta.json").write_bytes(data)
    for name, report in [("audit", meta), ("teacher", teacher)]:
        (out/(name+".json")).write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(teacher))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("out", type=Path)
    build(**vars(cli.parse_args()))
