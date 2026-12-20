"""C decisions from released training trajectories, before the official evaluation.

Collect all accepted counterfactuals first. This does not start a model job.
Compare fixed policies to a hindsight oracle on the same parents. A/B draws
are carried over from the small ver35 panel with immutable source digest.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from random import Random

import numpy as np

from panel_v34 import ROOT, decision, digest, fold, selector


def phase(r):
    if r["obs"]["signal"] == "init":
        return "initial"
    return "first" if "A14" in r["effective"] else "later"


def cost_table(rows):
    out = {}
    for split in ("train", "dev"):
        for stage in ("initial", "first", "later"):
            group = [r for r in rows if r["split"] == split and phase(r) == stage and not r["obs"].get("failed")]
            if not group:
                continue
            scores = [r["effective"] for r in group]
            assert all(g.keys() == scores[0].keys() for g in scores)
            out[split+"-"+stage] = dict(n=len(scores), oracle=np.mean([min(g.values()) for g in scores]),
                                       **{k: np.mean([g[k] for g in scores]) for k in scores[0]})
    return out


def targets(rows):
    # Compare each observed state with training-only peers in the same action
    # family. Centering costs removes engine difficulty. Never use dev costs
    # to label training rows. No counterfactual loss is included in a prompt.
    by_phase = defaultdict(list)
    for row in rows:
        if row["split"] == "train" and not row["obs"].get("failed"):
            by_phase[phase(row)].append(row)
    def risk(r, k):
        values = r["effective"]
        best = min(values.values())
        return min(1., (values[k]-best)/max(best, 1.))
    for row in rows:
        if row["split"] != "train":
            continue
        stage = phase(row)
        owner = row["id"].split("-")[1]
        peers = [t for t in by_phase[stage] if t["id"].split("-")[1] != owner]
        scores = {}
        for k in row["effective"]:
            prev = [risk(p, k) for p in peers if k in p["effective"]]
            r = risk(row, k)
            # A startup has not observed the target. On updates real evidence
            # from the new release warrants more weight than the population.
            weight = .85 if stage == "initial" else .80
            scores[k] = weight*r+(1-weight)*float(np.mean(prev)) if prev else r
        usable = [k for k, v in row["effective"].items()
                  if k == "A8" or v < row["effective"]["A8"]-1.e-7]
        # Favor the literal hold when all alternatives would be rejected.
        row["label"] = min(usable, key=lambda k: (round(scores[k], 7), k != "A8", k != "A1"))


def build(args):
    if decision.VERSION != "lora_ver36":
        raise ValueError("wrong controller version")
    archive = ROOT/"dist/lora_ver36.zip"
    stamp = digest(archive.read_bytes())
    assert f"{stamp}  {archive.name}" in (ROOT/"SHA256SUMS").read_text().splitlines()
    prior = json.loads((args.previous/"audit.json").read_bytes())
    body = (args.previous/"meta.json").read_bytes()
    if (prior["policy"] != "lora_ver35" or digest(body) != prior["sha256"]
            or prior["archive"] != digest((ROOT/"dist/lora_ver35.zip").read_bytes())):
        raise ValueError("source panel mismatch")
    args.out.mkdir(parents=True, exist_ok=False)
    rows, trace = defaultdict(list), []
    jobs = [(args.data, i, d, args.seed, args.draws) for i in range(args.folds) for d in range(4)]
    with ProcessPoolExecutor(args.workers) as pool:
        for examples, data in pool.map(fold, jobs):
            trace.extend(data)
            for r in examples:
                rows[r["prompt"]].append(r)
    book = []
    for g in rows.values():
        first = g[0]
        if any(r["split"] != first["split"] for r in g):
            raise ValueError("dev overlap")
        risk = {k:float(np.mean([r["effective"][k] for r in g])) for k in first["effective"]}
        best = min(risk, key=lambda k: (round(risk[k], 8), k != "A8"))
        book.append(dict(first, label=best, before=risk["A8"], effective=risk))
    oracle = cost_table(book)
    targets(book)
    (args.out/"trace.json").write_text(selector.dump(trace))
    (args.out/"book.json").write_text(selector.dump(book))
    (args.out/"costs.json").write_text(json.dumps(oracle, indent=2))
    picked = [r for r in json.loads(body) if r["task"] != "C" or r["obs"]["signal"] == "hold"]
    rng = Random(args.seed)
    rng.shuffle(book)
    for split in ("train", "dev"):
        candidates = [r for r in book if r["split"] == split]
        for stage, cap in (("initial", 48), ("first", 120), ("later", 120), ("retry", 24)):
            rows = [r for r in candidates if ("retry" if r["obs"].get("failed") else phase(r)) == stage]
            if split == "dev":
                picked.extend(rows[:16])
                continue
            # Repeat sparse first-release and startup prompts only. Repetitions
            # never count as independent engines, examples or measured wins.
            if rows:
                for j in range(min(cap, len(rows)*(4 if stage in ("initial", "first") else 1))):
                    r = rows[j%len(rows)]
                    picked.append(dict(r, id=r["id"]+"-v36-"+str(j)))
    train = [r for r in picked if r["split"] == "train"]
    dev = [r for r in picked if r["split"] == "dev"]
    assert len({r["id"] for r in picked}) == len(picked)
    assert not {r["prompt"] for r in train}.intersection(r["prompt"] for r in dev)
    assert all(r["label"] in r["obs"]["choices"] and
               r["prompt"] == digest(selector.dump(selector.transfer_messages(r["obs"])).encode())
               for r in picked)
    data = (selector.dump(picked)+"\n").encode()
    result = dict(policy=decision.VERSION, sha256=digest(data), archive=stamp, prior=prior["sha256"],
                  seed=args.seed, folds=args.folds, draws=args.draws, held_out=3, states=len(book),
                  train=len(train), dev=len(dev), distribution=Counter(r["task"] for r in train),
                  targets=Counter(r["obs"]["signal"]+"-"+r["label"] for r in train if r["task"]=="C"))
    (args.out/"meta.json").write_bytes(data)
    (args.out/"audit.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(dict(audit=result, costs=oracle), indent=2))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for name in ("data", "previous", "out"):
        p.add_argument(name, type=Path)
    for key, default in dict(folds=5, draws=8, workers=5, seed=36107).items():
        p.add_argument("--"+key, type=int, default=default)
    build(p.parse_args())
