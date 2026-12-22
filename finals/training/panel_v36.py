"""C decisions from released training trajectories, before the official evaluation.

Collect all accepted counterfactuals first. This does not start a model job.
Compare fixed policies to a hindsight oracle on the same parents. A/B draws
are carried over from a verified panel. For v37 prepare the A/B panel anew.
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


def teach38(book, *, continuation="A9"):
    """Separate an unobservable launch target from a measurable release.

    Learn the fleet preference before any target observations. For the
    first update, compare accepted forward errors conditional on sampling
    regularity and bias. Repeated windows of one engine get one vote.
    The conditional rule is a teacher only. No costs enter the live ZIP.
    """
    cells = defaultdict(lambda: defaultdict(list))
    for row in book:
        if row["split"] != "train" or row["obs"].get("failed"):
            continue
        loss = row["effective"]
        if "A16" in loss:
            key, pair = "fleet", ("A12", "A16")
        elif "A15" in loss:
            key = "-".join(row["obs"]["control"]["regime38"][1:])
            pair = ("A14", "A15")
        else:
            # Prefer the precommitted continuation only on a near tie.
            # A veto or a meaningful loss to another action is not a tie.
            best = loss[row["label"]]
            if (loss[continuation] <= best+.08*max(1., best)
                    and loss[continuation] < loss["A8"]-1.e-7):
                row["label"] = continuation
            continue
        owner = row["id"].split("-")[1]
        cells[key][owner].append((row, pair))
    notes = {}
    for key, blocks in cells.items():
        means = []
        for rows in blocks.values():
            costs = np.array([[r["effective"][k] for k in pair] for r, pair in rows])
            # Winsorize individual differences so that one catastrophic
            # episode cannot determine the whole class.
            means.append(float(np.mean(np.clip(costs[:, 1]-costs[:, 0], -2., 2.))))
        delta = float(np.mean(means))
        chosen = int(delta < 0.)
        for rows in blocks.values():
            for row, pair in rows:
                k = pair[chosen]
                loss = row["effective"]
                if loss[k] < loss["A8"]-1.e-7:
                    row["label"] = k
                elif row["label"] != "A8":
                    row["ambiguous"] = True
        notes[key] = dict(engines=len(blocks), n=sum(map(len, blocks.values())),
                          candidate_delta=delta, selected=pair[chosen])
    return notes


def informative(row):
    """A veto may make hold indistinguishable from a failed training run."""
    if row.get("ambiguous"):
        return False
    costs = row["effective"]
    lo, hi = min(costs.values()), max(costs.values())
    if hi-lo <= .01*max(1., lo):
        return False
    # A rejected alternative has the exact same prediction as hold. Only
    # supervise a voluntary hold if at least one *deployed* alternative was
    # observably worse and none was better.
    if row["label"] == "A8":
        return lo >= costs["A8"]-1.e-7 and hi-lo > .05*max(1., lo)
    return costs["A8"]-costs[row["label"]] > .01*max(1., lo)


def build(args):
    if decision.VERSION not in ("lora_ver36", "lora_ver37", "lora_ver38", "lora_ver39", "lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52"):
        raise ValueError("wrong controller version")
    current = decision.VERSION in ("lora_ver37", "lora_ver38", "lora_ver39", "lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52")
    archive = ROOT/"dist"/(decision.VERSION+".zip")
    stamp = digest(archive.read_bytes())
    assert f"{stamp}  {archive.name}" in (ROOT/"SHA256SUMS").read_text().splitlines()
    args.out.mkdir(parents=True, exist_ok=False)
    cache = args.out/"folds.json"
    rows, trace = defaultdict(list), []
    jobs = [(args.data, i, d, args.seed, args.draws) for i in range(args.folds) for d in range(4)]
    source = digest((args.data/"C/public/train.jsonl").read_bytes())
    keys = dict(archive=stamp, seed=args.seed, folds=args.folds, draws=args.draws, source=source)
    if args.cached:
        data = json.loads(args.cached.read_bytes())
        if data["keys"] != keys:
            raise ValueError("wrong source or schedule")
        trace, rows = data["trace"], data["rows"]
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            for examples, data in pool.map(fold, jobs):
                trace.extend(data)
                for r in examples:
                    rows[r["prompt"]].append(r)
        cache.write_text(selector.dump(dict(keys=keys, trace=trace, rows=rows)))
    if args.collect_only:
        return
    prior = json.loads((args.previous/"audit.json").read_bytes())
    body = (args.previous/"meta.json").read_bytes()
    expected = decision.VERSION if current else "lora_ver35"
    if (prior["policy"] != expected or digest(body) != prior["sha256"]
            or prior["archive"] != digest((ROOT/"dist"/(expected+".zip")).read_bytes())):
        raise ValueError("source panel mismatch")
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
    if decision.VERSION in ("lora_ver38", "lora_ver39", "lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52"):
        tail = getattr(args, "continuation", "local")
        if tail != "local" and decision.VERSION not in ("lora_ver39", "lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52"):
            raise ValueError("alternative continuation requires v39")
        teacher = teach38(book, continuation="A10" if tail == "balance" else "A9")
        if decision.VERSION in ("lora_ver39", "lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52"):
            teacher["continuation"] = tail
            if getattr(args, "stratified", False):
                teacher["first_release"] = "wide"
        (args.out/"teacher.json").write_text(json.dumps(teacher, indent=2))
    (args.out/"trace.json").write_text(selector.dump(trace))
    (args.out/"book.json").write_text(selector.dump(book))
    (args.out/"costs.json").write_text(json.dumps(oracle, indent=2))
    picked = [r for r in json.loads(body) if r["task"] != "C" or r["obs"]["signal"] == "hold"]
    rng = Random(args.seed)
    rng.shuffle(book)
    for split in ("train", "dev"):
        candidates = [r for r in book if r["split"] == split]
        quotas = (40, 112, 96, 12) if current else (48, 120, 120, 24)
        if decision.VERSION in ("lora_ver38", "lora_ver39", "lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52"):
            quotas = (48, 160, 112, 12)
        for stage, cap in zip(("initial", "first", "later", "retry"), quotas):
            rows = [r for r in candidates if ("retry" if r["obs"].get("failed") else phase(r)) == stage]
            if split == "dev":
                picked.extend(rows[:16])
                continue
            if current:
                # Hold-only idle states stay in the A/B schedule. Keep all
                # development prompts, including the ambiguous decisions.
                rows = [r for r in rows if informative(r)]
            if decision.VERSION in ("lora_ver38", "lora_ver39", "lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52") and stage == "first":
                # Grouped supervision should preserve minority strategies.
                # Keep distinct state IDs and limit supervised hold prompts.
                limits = (("A14", 18), ("A15", 18), ("A8", 4))
                if getattr(args, "stratified", False):
                    # Use each selected training row once from a shuffled pool,
                    # with three rate examples per arrival. No repeated windows
                    # to manufacture "independent" states from a tiny fleet.
                    limits = (("A14", 36), ("A15", 108), ("A8", 16))
                rows = [r for k, n in limits
                        for r in [v for v in rows if v["label"] == k][:n]]
            # Repeat sparse first-release and startup prompts only. Repetitions
            # never count as independent engines, examples or measured wins.
            if rows:
                repeat = stage == "initial" or (
                    stage == "first" and not getattr(args, "stratified", False))
                for j in range(min(cap, len(rows)*(4 if repeat else 1))):
                    r = rows[j%len(rows)]
                    picked.append(dict(r, id=r["id"]+("-v"+decision.VERSION[-2:]+"-")+str(j)))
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
    if current:
        result.update(held_out_role="target_only", source_engines=3,
                      value_filter="separate actual harm from ties and vetoes")
    (args.out/"meta.json").write_bytes(data)
    (args.out/"audit.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(dict(audit=result, costs=oracle), indent=2))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--stratified", action="store_true",
                   help="use a wider v39 first-release panel without upsampling")
    p.add_argument("--continuation", choices=("local", "balance"), default="local")
    for name in ("data", "previous", "out"):
        p.add_argument(name, type=Path)
    for key, default in dict(folds=5, draws=8, workers=5, seed=36107).items():
        p.add_argument("--"+key, type=int, default=default)
    p.add_argument("--collect-only", action="store_true")
    p.add_argument("--cached", type=Path)
    build(p.parse_args())
