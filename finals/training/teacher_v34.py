"""Denoise the C labels with grouped training-only relative losses.

No device id, episode number or unreleased measurement is used for grouping.
The compact experiment is a reproducible downsample of the same supervision.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import random

import numpy as np


def group(row):
    o = row["obs"]
    if o["signal"] == "hold":
        return ("hold",)
    if o["signal"] == "init":
        return ("init",)
    c = o["control"]
    a = c["state"]
    phase = "resolved" if a[6] >= 8 else "moving" if a[7] >= 3 else "noisy"
    if o.get("failed"):
        return ("retry", o["reject"]["reason"], *o["failed"])
    return ("update", c["prior"] == "cold", phase, c["bias"], a[3] < 8)


def score(rows, keys):
    errors = np.array([[r["effective"][k] for k in keys] for r in rows])
    # The scale floor makes tiny terminal differences less important.
    regret = (errors-errors.min(1, keepdims=True))/np.maximum(1., errors.min(1, keepdims=True))
    return np.minimum(regret, 2.).mean(0)


def build(source, out, count, seed, smooth, stable):
    meta = json.loads((source/"audit.json").read_bytes())
    data = (source/"meta.json").read_bytes()
    assert meta["sha256"] == sha256(data).hexdigest() and meta["policy"] == "lora_ver34"
    rows = json.loads(data)
    dev = [r for r in rows if r["split"] == "dev"]
    examples = [r for r in rows if r["split"] == "train"]
    ab = [r for r in examples if r["task"] != "C"]
    unique = {r["prompt"]: r for r in reversed(examples) if r["task"] == "C"}
    groups, parent = defaultdict(list), defaultdict(list)
    for r in unique.values():
        g = group(r)
        groups[g].append(r)
        parent[tuple(r["effective"])].append(r)
    teacher = {}
    for g, members in groups.items():
        keys = tuple(members[0]["effective"])
        ref = score(parent[keys], keys)
        cost = (score(members, keys)*len(members)+smooth*ref)/(len(members)+smooth)
        # Equal predictions under universal veto should preserve the parent.
        winner = min(range(len(keys)), key=lambda i: (round(cost[i], 7), keys[i] != "A8"))
        teacher[g] = keys[winner]
    rng = random.Random(seed)
    rng.shuffle(ab)
    if stable:
        # Keep the previously successful full-menu B training examples.
        # All retries still use their original observed winners.
        ab = [r for r in ab if r["task"] != "B" or r["obs"]["signal"] != "update"
              or r["obs"].get("failed") or r["label"] == "A2"]
    release = [r for r in unique.values() if r["obs"]["signal"] == "update"]
    first = [r for r in examples if r["task"] == "C" and r["obs"]["signal"] != "update"]
    rng.shuffle(release)
    rng.shuffle(first)
    first.sort(key=lambda r: r["obs"]["signal"] != "hold")
    batch = release[:count]+first[:max(40, count//8)]
    student = [dict(r, label=teacher[group(r)]) for r in batch]
    new = student+ab[:max(120, count//2)]+dev
    assert all(r["label"] in r["obs"]["choices"] for r in new)
    audit = dict(source=meta["sha256"], policy=meta["policy"], archive=meta["archive"],
                 seed=seed, count=count, smooth=smooth, states=len(unique), groups=len(groups),
                 targets=Counter(f"{r['obs']['signal']}-{r['label']}" for r in student))
    audit["stable"] = stable
    out.mkdir(parents=True, exist_ok=False)
    buf = (json.dumps(new, ensure_ascii=False, separators=(",", ":"), allow_nan=False)+"\n").encode()
    (out/"meta.json").write_bytes(buf)
    audit.update(sha256=sha256(buf).hexdigest(), training=len(new)-len(dev))
    (out/"audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    (out/"teacher.json").write_text(json.dumps([dict(group=g, action=a, n=len(groups[g]))
                                                for g, a in teacher.items()], indent=2))
    print(audit["training"], audit["targets"])


if __name__ == "__main__":
    os.umask(0o077)
    p = ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=3339)
    p.add_argument("--seed", type=int, default=3410)
    p.add_argument("--smooth", type=int, default=16)
    p.add_argument("--stable", action="store_true")
    build(**vars(p.parse_args()))
