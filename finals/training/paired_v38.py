"""Compare R7 with v38 and test the first update on the same parent.

Use --follow to check the remaining actions against the sampled policy.
Use live_v37.py --version 38 for complete interactive trajectories.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

import numpy as np
from bench_random_v34 import archive, inspect, sampler, service, summary
from freeze_ab_v38 import R7_ZIP

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import selector


def read(file):
    return json.loads(file.read_bytes())


def followup(args, rows, uri):
    """Check action agreement on the other turns. Sample identical prompts once."""
    distinct = {}
    traces = []
    for r in rows:
        root = {"arrival": args.arrival, "rate": args.rate}[r["choice"]]
        path = root/f"s{r['seed']}-d{r['device']}-v38"/"rounds.jsonl"
        steps = []
        for line in path.read_text().splitlines():
            turn = json.loads(line)
            if turn["round"] == 3:
                continue  # sampled in the first-update comparison
            call, = turn["calls"]
            msg = [dict(role="user", content=selector.dump(call["observation"]))]
            key = sha256(selector.dump(msg).encode()).hexdigest()
            assert key == call["input_sha256"]
            assert call["max_tokens"] == (2 if call["observation"]["choices"] == ["hold"] else 10)
            distinct[key] = msg
            steps.append((key, turn["choice"], call["mapping"]))
        traces.append(steps)
    if args.execute:
        with args.follow.open("x") as stream, service(args) as proc:
            print(json.dumps(list(distinct.values())), file=proc.stdin, flush=True)
            for msg in distinct.values():
                call = json.loads(proc.stdout.readline())
                assert call["messages"] == msg and call["model"] == uri
                print(json.dumps(call), file=stream, flush=True)
    answers = {}
    calls = list(map(json.loads, args.follow.read_text().splitlines()))
    for (key, msg), call in zip(distinct.items(), calls, strict=True):
        assert call["messages"] == msg and call["model"] == uri
        answers[key] = call["raw"]
    counts = Counter()
    for r, steps in zip(rows, traces, strict=True):
        for key, action, mapping in steps:
            name, why = selector.parse_method(answers[key], mapping)
            if why or mapping[name] != action:
                counts[why or "diverged"] += 1
                if args.resolve:
                    job, = read(args.resolve/"manifest.json")["jobs"]
                    assert (r["device"], r["seed"]) == (job["device"], job["seed"])
                    stamp = archive("38")
                    pair, report, _ = inspect(args.resolve, job, "v38", stamp, None, uri)
                    assert pair[1] == r["match"][0] and not report["fallback"]
                    r["checked"] = report
                break
        else:
            counts["matched"] += 1
            r["checked"] = r["routed"]
    return dict(distinct=len(answers), trajectories=counts)


def paired(args):
    stamp, uri = archive("38"), sampler(args.weights)
    if read(args.weights.parent/"config.json")["archive"] != stamp:
        raise ValueError("weights not trained on this archive")
    reference = read(args.r7/"manifest.json")
    results, prompts = [], []
    for name, root, ver, initial, update in (
            ("R7", args.r7, "v36", "scale", "arrival"),
            ("arrival", args.arrival, "v38", "clock", "arrival"),
            ("rate", args.rate, "v38", "clock", "rate")):
        listing = read(root/"manifest.json")
        assert listing["jobs"] == reference["jobs"] and listing["source"] == reference["source"]
        assert listing["packages"][ver] == (R7_ZIP if name == "R7" else stamp)
        assert listing["actions"] == [initial, update] and listing["policy"] == "fixed"
        for i, (job, row) in enumerate(zip(listing["jobs"], read(root/"paired.json")["windows"], strict=True)):
            assert (row["device"], row["seed"]) == (job["device"], job["seed"])
            folder = root/f"s{row['seed']}-d{row['device']}-{ver}"
            assert (folder/"zip.sha256").read_text().strip() == listing["packages"][ver]
            rounds = list(map(json.loads, (folder/"rounds.jsonl").read_text().splitlines()))
            assert len(rounds) == 10 and not row[ver]["fallback"]
            match = [rounds[0]["parent_sha256"]]+[(r["train_sha256"], r["validation_sha256"]) for r in rounds]
            if name == "R7":
                results.append(dict(seed=row["seed"], device=row["device"], match=match))
            assert match == results[i]["match"]
            results[i][name] = row[ver]
            if name == "R7":
                continue
            obs = rounds[2]["calls"][0]
            msg = [dict(role="user", content=selector.dump(obs["observation"]))]
            digest = sha256(selector.dump(msg).encode()).hexdigest()
            assert digest == obs["input_sha256"] and obs["max_tokens"] == 10
            if name == "arrival":
                prompts.append(msg)
                results[i].update(parent=rounds[2]["parent_sha256"], prompt=digest)
            assert results[i]["parent"] == rounds[2]["parent_sha256"] and msg == prompts[i]
    if args.execute and not args.output.exists():
        with args.output.open("x") as stream, service(args) as proc:
            print(json.dumps(prompts), file=proc.stdin, flush=True)
            for msg in prompts:
                call = json.loads(proc.stdout.readline())
                assert call["messages"] == msg and call["model"] == uri
                print(json.dumps(call), file=stream, flush=True)
    calls = list(map(json.loads, args.output.read_text().splitlines()))
    for row, msg, call in zip(results, prompts, calls, strict=True):
        assert call["messages"] == msg and call["model"] == uri
        obs = json.loads(msg[0]["content"])
        choice, error = selector.parse_method(call["raw"], obs["choices"])
        row["choice"] = "invalid" if error else choice
        if choice in ("arrival", "rate") and not error:
            row["routed"] = row[choice]
    versions = ["R7", "arrival", "rate"]
    if all("routed" in r for r in results):
        versions.append("routed")
    ref = np.array([r["R7"]["stages"] for r in results])
    out = dict(actions=Counter(r["choice"] for r in results), count=len(results),
               s2_oracle=float(np.mean([min(r[k]["stages"][1] for k in ("arrival", "rate"))**2
                                        for r in results])**.5))
    if args.follow and "routed" in versions:
        out["continuation"] = followup(args, results, uri)
        if all("checked" in r for r in results):
            versions.append("checked")
    for k in versions:
        stats = summary(results, [k])[k]
        diff = np.array([r[k]["stages"] for r in results])-ref
        # The scripted host has no billing counters. The sampling
        # receipts describe separate calls, never zero-cost evaluation.
        stats.pop("tokens")
        stats.update(better=(diff < -1.e-7).sum(0).tolist(), worse=(diff > 1.e-7).sum(0).tolist())
        out[k] = stats
    out["sampled_tokens"] = sum(c["input"]+c["output"] for c in calls)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for name in ("data", "r7", "arrival", "rate", "weights", "python", "tokenizer", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--resolve", type=Path, help="ten-round SDK replay for a diverging path")
    cli.add_argument("--follow", type=Path, help="also verify remaining distinct prompts on the chosen paths")
    cli.add_argument("--execute", action="store_true", help="bill missing first updates and optional follow-up calls")
    cli.set_defaults(policy="live", version="38")
    paired(cli.parse_args())
