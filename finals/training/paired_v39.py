"""Match complete SDK paths, verifying every selected action with the Sampler.

Read only public-training replays. Deduplicate exact prompts offline, keyed
by their SHA-256 and bound to a single checkpoint. An unrepresented branch
requires a fresh interactive ten-round replay, never an imputed score.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from bench_random_v34 import archive, bench, inspect, sampler, service, summary
from freeze_ab_v39 import R7_ZIP

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import selector


def read(path):
    return json.loads(path.read_bytes())


def prompt(call):
    body = call["observation"]
    messages = [dict(role="user", content=selector.dump(body))]
    key = sha256(selector.dump(messages).encode()).hexdigest()
    assert key == call["input_sha256"] and call["max_tokens"] == (2 if body["choices"] == ["hold"] else 10)
    return key, messages


def load(args):
    plan = read(args.rate/"manifest.json")
    assert len(plan["jobs"]) == 36
    rows, bank = [], []
    for label, folder, version, initial, update in (
            ("ver37", args.ver37, "v37", "flight", "arrival-balance"),
            ("R7", args.r7, "v36", "scale", "arrival"),
            ("rate", args.rate, "v39", "clock", "rate"),
            ("arrival", args.arrival, "v39", "clock", "arrival"),
            ("rate_balance", args.rate_balance, "v39", "clock", "rate-balance"),
            ("arrival_balance", args.arrival_balance, "v39", "clock", "arrival-balance")):
        listing = read(folder/"manifest.json")
        assert listing["jobs"] == plan["jobs"] and listing["source"] == plan["source"]
        stamp = R7_ZIP if label == "R7" else archive(version[1:])
        assert listing["packages"][version] == stamp
        assert listing["actions"] == [initial, update] and listing["policy"] == "fixed"
        for i, job in enumerate(plan["jobs"]):
            pair, result, _ = inspect(folder, job, version, stamp, listing["actions"])
            if label == "ver37":
                rows.append(dict(job=job, pair=pair))
                bank.append({})
            row = rows[i]
            assert pair == row["pair"] and not result["fallback"]
            row[label] = result
            if version == "v39":
                path = bench.folder(folder, job, version)/"rounds.jsonl"
                trace = [json.loads(line) for line in path.read_text().splitlines()]
                assert len(trace) == 10
                bank[i][label] = trace
    return rows, bank


def interactive(args, i, row, uri):
    folder = args.output/f"job{i}"
    if not folder.exists() and args.execute:
        command = [sys.executable, "-B", Path(__file__).with_name("live_v37.py"),
                   args.data, args.rate, args.weights, args.python, args.tokenizer,
                   folder, "--version", "39", "--job", str(i), "--execute"]
        subprocess.run(command, check=True, stdout=sys.stderr)
    job, = read(folder/"manifest.json")["jobs"]
    assert job == row["job"]
    pair, result, _ = inspect(folder, job, "v39", archive("39"), None, uri)
    assert pair == row["pair"] and not result["fallback"]
    return result, bench.folder(folder, job, "v39")


def run(args):
    rows, bank = load(args)
    uri = sampler(args.weights)
    assert read(args.weights.parent/"config.json")["archive"] == archive("39")
    args.output.mkdir(exist_ok=True)
    log = args.output/"samples.jsonl"
    receipts = {}
    if log.exists():
        for line in log.read_text().splitlines():
            call = json.loads(line)
            assert call["model"] == uri
            key = sha256(selector.dump(call["messages"]).encode()).hexdigest()
            assert key not in receipts
            receipts[key] = call
    choices = Counter()
    with service(args) as proc:
        for step in range(10):
            needed = {}
            for paths in bank:
                if not paths:
                    continue
                turns = [path[step] for path in paths.values()]
                assert len({r["parent_sha256"] for r in turns}) == 1
                assert len({r["calls"][0]["input_sha256"] for r in turns}) == 1
                key, msg = prompt(turns[0]["calls"][0])
                if key not in receipts:
                    needed[key] = msg
            if needed:
                if not args.execute:
                    raise ValueError("missing paid receipts")
                with log.open("a") as stream:
                    print(json.dumps(list(needed.values())), file=proc.stdin, flush=True)
                    for key, msg in needed.items():
                        call = json.loads(proc.stdout.readline())
                        assert call["model"] == uri and call["messages"] == msg
                        print(json.dumps(call), file=stream, flush=True)
                        receipts[key] = call
            for paths in bank:
                for label, path in list(paths.items()):
                    turn = path[step]
                    call, = turn["calls"]
                    key, msg = prompt(call)
                    assert receipts[key]["messages"] == msg
                    action, why = selector.parse_method(receipts[key]["raw"], call["mapping"])
                    if why or call["mapping"][action] != turn["choice"]:
                        del paths[label]
    active = 0
    for i, (row, paths) in enumerate(zip(rows, bank, strict=True)):
        if paths:
            label, = paths
            row["checked"] = row[label]
            trace = paths[label]
        else:
            label = "interactive"
            row["checked"], path = interactive(args, i, row, uri)
            trace = [json.loads(s) for s in (path/"rounds.jsonl").read_text().splitlines()]
        row["path"] = label
        choices[label] += 1
        key = trace[2]["choice"]
        review = trace[2]["results"].get(key, {}).get("review", {})
        row["active"] = bool(trace[2]["model_adopted"] and review.get("rate", {}).get("active"))
        active += row["active"]
    names = ["ver37", "R7", "arrival", "rate", "arrival_balance", "rate_balance", "checked"]
    stats = summary(rows, names)
    for name in names:
        stats[name].pop("tokens")
    stats.update(paths=choices, distinct=len(receipts), active=active,
                 actions=[Counter(r["checked"]["actions"][i] for r in rows) for i in range(10)],
                 s2_oracle=float(np.sqrt(np.mean([min(r["arrival"]["stages"][1],
                                                     r["rate"]["stages"][1])**2 for r in rows]))))
    for name in ("ver37", "R7", "rate_balance"):
        diff = np.array([[r["checked"]["rmse"]-r[name]["rmse"],
                          *np.subtract(r["checked"]["stages"], r[name]["stages"])] for r in rows])
        stats["vs_"+name] = dict(better=(diff < -1.e-7).sum(0).tolist(),
                                 worse=(diff > 1.e-7).sum(0).tolist())
    stats["per_device"] = [summary([r for r in rows if r["job"]["device"] == i],
                                   ["checked"])["checked"]["stages"] for i in range(4)]
    print(json.dumps(stats, allow_nan=False, indent=2))


if __name__ == "__main__":
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for key in ("data", "ver37", "r7", "rate", "arrival", "rate_balance", "arrival_balance",
                "weights", "python", "tokenizer", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--execute", action="store_true", help="bill missing samples and divergent trajectories")
    opts = cli.parse_args()
    opts.policy, opts.version = ("live" if opts.execute else "audit"), "39"
    run(opts)
