"""Regret pooling for short releases with a stable A/B rehearsal batch."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import random

import numpy as np


def cohort(row):
    o = row["obs"]
    key = (o["signal"], *o["choices"])
    if o["signal"] == "update" and not o.get("failed"):
        c = o["control"]
        key += (c["prior"] == "cold", c["bias"])
    return key


def make(src, out, seed, power, repeats, stable, relative, full):
    meta = json.loads((src/"audit.json").read_bytes())
    raw = (src/"meta.json").read_bytes()
    assert meta["policy"] == "lora_ver34" and sha256(raw).hexdigest() == meta["sha256"]
    rows = json.loads(raw)
    train = [r for r in rows if r["split"] == "train"]
    unique = {r["prompt"]: r for r in reversed(train)}
    groups = defaultdict(list)
    ab = []
    for row in unique.values():
        if row["task"] == "C":
            groups[cohort(row)].append(row)
        else:
            ab.append(row)
    rng = random.Random(seed)
    student, record = [], []
    for key, states in groups.items():
        allowed = states[0]["effective"]
        cost = {k: float(np.mean([r["effective"][k]**power for r in states])**(1./power)) for k in allowed}
        if relative and key[0] == "init":
            from teacher_v34 import score
            cost = dict(zip(allowed, score(states, tuple(allowed)), strict=True))
        target = min(cost, key=lambda k: (cost[k], k != "A8"))
        record.append(dict(key=key, samples=len(states), loss=cost, label=target))
        rng.shuffle(states)
        limit = 8 if states[0]["obs"].get("failed") else 60
        for r in (states if full else states[:limit]):
            copies = 6 if r["obs"]["signal"] == "hold" else 1
            if full and r["obs"]["signal"] == "init":
                copies = 6
            if full and r["obs"]["signal"] == "hold":
                copies = 36
            student.extend(dict(r, label=target, id=r["id"]+f"-c{j}") for j in range(copies))
    # Replay only training examples, never the assessment prompts. In the
    # stable arm, filter the unrestricted B updates to old track winners.
    # Keep all retry labels, including alternatives to a rejected track.
    for row in ab:
        if (stable and row["task"] == "B" and row["obs"]["signal"] == "update"
                and not row["obs"].get("failed") and row["label"] != "A2"):
            continue
        copies = repeats
        if row["task"] == "B" and row["obs"]["signal"] == "update" and row["label"] == "A2":
            copies *= 3
        student.extend(dict(row, id=row["id"]+f"-ab{j}") for j in range(copies))
    panel = student+[r for r in rows if r["split"] == "dev"]
    assert all(r["label"] in r["obs"]["choices"] for r in panel)
    body = (json.dumps(panel, ensure_ascii=False, allow_nan=False, separators=(",", ":"))+"\n").encode()
    audit = dict(source=meta["sha256"], policy=meta["policy"], archive=meta["archive"],
                 seed=seed, power=power, repeats=repeats, training=len(student),
                 sha256=sha256(body).hexdigest(),
                 targets=Counter(f"{r['obs']['signal']}-{r['label']}" for r in student if r["task"] == "C"))
    audit.update(stable=stable, relative=relative, full=full)
    out.mkdir(parents=True, exist_ok=False)
    (out/"meta.json").write_bytes(body)
    (out/"audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    (out/"groups.json").write_text(json.dumps(record, indent=2))
    print(audit["training"], audit["targets"])


if __name__ == "__main__":
    os.umask(0o077)
    p = ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=3419)
    p.add_argument("--power", type=int, choices=(1, 2), default=1)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--stable", action="store_true")
    p.add_argument("--relative", action="store_true")
    p.add_argument("--full", action="store_true")
    make(**vars(p.parse_args()))
