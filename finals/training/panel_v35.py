"""Small state-specific SFT panel. Fit on three engines only; reserve the fourth.

Within each industrial fold another whole engine is held out for labels.
Labels describe the risk of actually *deploying* a proposed update after
review. No candidate scores, target identity, or future targets enter prompts.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from random import Random

import numpy as np

from panel_v34 import AB, ROOT, decision, digest, fold, selector


def encode(row):
    obs = dict(row["obs"], lean=True)
    prompt = digest(selector.dump(selector.transfer_messages(obs)).encode())
    return dict(row, obs=obs, prompt=prompt)


def features(row):
    c = row["obs"]["control"]
    s = c["state"]
    # Distances use only pre-decision release evidence. Units are cycles,
    # phase fraction and normalized damage, no per-device normalization.
    return np.array([c["prior"] == "cold", s[12]*2, np.arcsinh(s[6]/5),
                     np.arcsinh(s[7]/4), np.arcsinh(s[11]/4), s[10],
                     np.arcsinh(s[2]/3), np.arcsinh(c["error"][1]/3),
                     np.arcsinh(s[3]/10), s[14], c["gas"][1]])


def supervise(row, bank, design, *, initial_trial=False):
    costs = row["effective"]
    keys = list(costs)
    if row["obs"]["signal"] == "init":
        # There is no target flight yet. Train the selector to choose between
        # unconditional lifetime and a sample-conditioned scale estimator.
        return row["label"]
    x = features(row)
    # Use matched training states on other engines as a variance reducer.
    owner = row["id"].split("-")[1]
    nearest = []
    for dev, refs in bank.items():
        if dev == owner:
            continue
        d = np.sum((design[dev]-x)**2, axis=1)
        nearest.extend(refs[i] for i in np.argsort(d)[:8])
    def regret(r):
        a = np.array([r["effective"][k] for k in keys])
        return np.minimum(1., (a-a.min())/max(1., a.min()))
    loss = regret(row)
    if nearest:
        loss = .5*loss + .5*np.mean([regret(r) for r in nearest], axis=0)
    # Only pay for a new fit if it beats the deployed parent. Otherwise
    # prefer a stable long clock when a short correction is indistinguishable.
    # Several short-term actions often yield identical accepted predictions.
    # Avoid teaching "carry" by default for these ties. Prefer a bounded
    # extension under weak signals, terminal-rate fitting for mature wear,
    # and a balanced forecast between them. A clear risk advantage wins.
    margins = [("A8", .005), ("A1", .008)]
    if not initial_trial:
        a = row["obs"]["control"]["state"]
        primary = "A10" if a[6] <= 6. else "A11" if a[12] < .35 else "A9"
        margins = [("A8", .005), (primary, .025), ("A10", .015), ("A11", .01)]
    for k, margin in margins:
        if k in keys and loss[keys.index(k)] <= loss.min()+margin:
            return k
    return keys[int(np.argmin(loss))]


def build(args):
    if decision.VERSION != "lora_ver35" or digest(args.previous.read_bytes()) != AB:
        raise ValueError("version or A/B source mismatch")
    args.out.mkdir(parents=True, exist_ok=False)
    jobs = [(args.data, i, d, args.seed, args.draws) for i in range(args.folds) for d in range(4)]
    groups, traces = defaultdict(list), []
    with ProcessPoolExecutor(args.workers) as pool:
        for examples, log in pool.map(fold, jobs):
            traces.extend(log)
            for row in examples:
                groups[row["prompt"]].append(row)
    rows = []
    for peers in groups.values():
        first = peers[0]
        if any(r["split"] != first["split"] for r in peers):
            raise ValueError("development prompt overlaps training")
        costs = {k: float(np.mean([r["effective"][k] for r in peers])) for k in first["effective"]}
        best = min(costs, key=lambda k: (round(costs[k], 8), k != "A8"))
        rows.append(dict(first, label=best, effective=costs, before=costs["A8"]))
    (args.out/"book.json").write_text(selector.dump(rows))
    (args.out/"trajectory.json").write_text(selector.dump(traces))
    random = Random(args.seed)
    random.shuffle(rows)
    bank = defaultdict(list)
    for r in rows:
        if r["split"] == "train" and r["obs"]["signal"] == "update" and not r["obs"].get("failed"):
            bank[r["id"].split("-")[1]].append(r)
    if set(bank) != {"0", "1", "2"}:
        raise ValueError("unexpected source engines")
    design = {k: np.array([features(r) for r in v]) for k, v in bank.items()}
    picked = []
    for split in ("train", "dev"):
        source = [r for r in rows if r["split"] == split]
        cold = [r for r in source if r["obs"]["signal"] == "init"]
        update = [r for r in source if r["obs"]["signal"] == "update"]
        normal = [r for r in update if not r["obs"].get("failed")]
        retry = [r for r in update if r["obs"].get("failed")]
        if split == "dev":
            picked.extend(cold+normal[:40]+retry[:8])
            continue
        for r in cold+normal[:args.size]+retry[:args.size//6]:
            label = supervise(r, bank, design, initial_trial=args.initial_trial)
            for j in range(3 if r["obs"]["signal"] == "init" else 1):
                picked.append(dict(r, label=label, id=f"{r['id']}-p{j}"))
    idle = dict(task="C", signal="hold", typed=True, clock=True, word=True, choices={"A8": None})
    for j in range(10):
        picked.append(encode(dict(task="C", obs=idle, label="A8", id=f"idle-{j}", split="train")))
    # Exactly the original A/B training records, with ver34's track-only
    # rehearsal for ordinary B updates. No test outcomes enter selection.
    ab = {r["prompt"]: r for r in json.loads(args.previous.read_bytes()) if r["task"] in ("A", "B")}
    for row in ab.values():
        obs = row["obs"]
        normal_b = row["task"] == "B" and obs["signal"] == "update" and not obs.get("failed")
        if row["split"] == "train" and normal_b and row["label"] != "A2":
            continue
        n = 1 if row["split"] == "dev" else 4 if normal_b else 2
        for j in range(n):
            picked.append(encode(dict(row, id=f"{row['id']}-r{j}")))
    train = [r for r in picked if r["split"] == "train"]
    dev = [r for r in picked if r["split"] == "dev"]
    if ({r["prompt"] for r in train} & {r["prompt"] for r in dev}
            or len({r["id"] for r in picked}) != len(picked)
            or any(r["label"] not in r["obs"]["choices"] for r in picked)):
        raise ValueError("panel integrity failure")
    body = (selector.dump(picked)+"\n").encode()
    archive = ROOT/"dist/lora_ver35.zip"
    audit = dict(policy=decision.VERSION, sha256=digest(body), archive=digest(archive.read_bytes()),
                 prior_ab=AB, seed=args.seed, folds=args.folds, draws=args.draws,
                 held_out=3, states=len(rows), engine_updates=len(traces)-len(jobs),
                 train=len(train), dev=len(dev), distribution=Counter(r["task"] for r in train),
                 targets=Counter(f"{r['obs']['signal']}-{r['label']}" for r in train if r["task"] == "C"))
    (args.out/"meta.json").write_bytes(body)
    (args.out/"audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    print(selector.dump(audit))


if __name__ == "__main__":
    os.umask(0o077)
    p = ArgumentParser()
    for key in ("data", "previous", "out"):
        p.add_argument(key, type=Path)
    for key, default in dict(seed=35017, folds=8, draws=8, workers=6, size=192).items():
        p.add_argument("--"+key, type=int, default=default)
    p.add_argument("--initial-trial", action="store_true", help="first release candidate tie preference")
    build(p.parse_args())
