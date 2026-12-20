"""Compress same-parent regret with a shallow cost-sensitive policy tree.

Group by the legal menu. Only the finalized messages are used as features.
Keep the reference development rows identical, including their labels.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import random

import numpy as np


def values(row):
    c = row["obs"]["control"]
    x = {}
    for name, a in c.items():
        if isinstance(a, str):
            x[name+"="+a] = 1.
        elif isinstance(a, list):
            x.update({f"{name}.{j}": v for j, v in enumerate(a)})
        else:
            x[name] = a
    if "rejected_delta" in row["obs"]:
        x["fresh"], x["history"] = row["obs"]["rejected_delta"]
    return x


def fit(rows, depth, leaf, power):
    keys = list(rows[0]["effective"])
    z = [values(r) for r in rows]
    fields = sorted(set().union(*(v.keys() for v in z)))
    x = np.array([[v.get(k, 0.) for k in fields] for v in z])
    y = np.array([[r["effective"][k] for k in keys] for r in rows])
    # Penalize errors far from the best action. A tied, unproductive fit
    # carries a small resource cost when holding is in fact optimal.
    y = y**power-y.min(axis=1, keepdims=True)**power
    y = np.minimum(y, 20.)
    y += .002*((y[:, keys.index("A8")] == 0.)[:, None] & (np.array(keys) != "A8"))
    def grow(ids, level):
        total = y[ids].sum(0)
        best, cut = total.min(), None
        if level > 0 and len(ids) >= leaf*2:
            for j, name in enumerate(fields):
                order = ids[np.argsort(x[ids, j], kind="stable")]
                xs = x[order, j]
                positions = np.flatnonzero(xs[:-1] < xs[1:])+1
                positions = positions[(positions >= leaf) & (positions <= len(ids)-leaf)]
                if not len(positions):
                    continue
                left = y[order].cumsum(0)[positions-1]
                cost = left.min(1)+(total-left).min(1)
                i = cost.argmin()
                if cost[i] < best-1.e-7:
                    best = cost[i]
                    p = positions[i]
                    cut = (name, float((xs[p-1]+xs[p])/2.), order[:p], order[p:])
        if cut is None:
            return dict(n=len(ids), choice=keys[total.argmin()])
        name, t, left, right = cut
        return dict(n=len(ids), name=name, threshold=t, left=grow(left, level-1), right=grow(right, level-1))
    return grow(np.arange(len(rows)), depth)


def classify(tree, row):
    x = values(row)
    while "choice" not in tree:
        tree = tree["left" if x.get(tree["name"], 0.) < tree["threshold"] else "right"]
    return tree["choice"]


def make(src, out, depth, count, seed, power, leaf):
    meta = json.loads((src/"audit.json").read_bytes())
    raw = (src/"meta.json").read_bytes()
    assert meta["policy"] == "lora_ver34" and sha256(raw).hexdigest() == meta["sha256"]
    rows = json.loads(raw)
    training = [r for r in rows if r["split"] == "train"]
    dev = [r for r in rows if r["split"] == "dev"]
    unique = {r["prompt"]: r for r in reversed(training) if r["task"] == "C"}
    def group(row):
        return (row["obs"]["signal"], *row["obs"]["choices"])
    buckets = defaultdict(list)
    for row in unique.values():
        if row["obs"]["signal"] != "hold":
            buckets[group(row)].append(row)
    trees = {k: fit(v, depth if k[0] == "update" else 0, leaf, power) for k, v in buckets.items()}
    def predict(r):
        return classify(trees[group(r)], r) if group(r) in trees else "A8"
    ab = [r for r in training if r["task"] != "C"]
    init = [r for r in training if r["task"] == "C" and r["obs"]["signal"] != "update"]
    update = [r for r in unique.values() if r["obs"]["signal"] == "update"]
    rng = random.Random(seed)
    for batch in (ab, init, update):
        rng.shuffle(batch)
    init.sort(key=lambda r: r["obs"]["signal"] != "hold")
    selected = init[:max(42, count//7)]+update[:count]
    distill = [dict(r, label=predict(r)) for r in selected]
    panel = distill+ab[:max(150, count//2)]+dev
    assert all(r["label"] in r["obs"]["choices"] for r in panel)
    body = (json.dumps(panel, ensure_ascii=False, allow_nan=False, separators=(",", ":"))+"\n").encode()
    audit = dict(source=meta["sha256"], policy=meta["policy"], archive=meta["archive"], states=len(unique),
                 seed=seed, count=count, depth=depth, leaf=leaf, power=power, training=len(panel)-len(dev),
                 sha256=sha256(body).hexdigest(),
                 targets=Counter(f"{r['obs']['signal']}-{r['label']}" for r in distill))
    out.mkdir(parents=True, exist_ok=False)
    (out/"meta.json").write_bytes(body)
    (out/"audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    (out/"trees.json").write_text(json.dumps([dict(menu=k, tree=v) for k, v in trees.items()], indent=2))
    print(audit["training"], audit["targets"])


if __name__ == "__main__":
    os.umask(0o077)
    p = ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--count", type=int, default=400)
    p.add_argument("--seed", type=int, default=3414)
    p.add_argument("--depth", type=int, default=3)
    p.add_argument("--leaf", type=int, default=112)
    p.add_argument("--power", type=float, default=2.)
    make(**vars(p.parse_args()))
