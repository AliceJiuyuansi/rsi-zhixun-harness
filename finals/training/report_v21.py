"""Audit archive identity, paired development replays and fresh SDK receipts."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path

import numpy as np

from compare_v17 import key, read, summarize
from report_v17 import lines, load, usage, fingerprint, digest
from replay_transfer import ROOT


def compare(folder, versions=(20, 21)):
    result = {}
    with (folder/"paired.csv").open("w", newline="") as f:
        pairs = csv.writer(f)
        pairs.writerow(["group", "fold", "skip", "schedule", "offset", "count",
                        *[f"v{v}_S{i}" for v in versions for i in range(1, 6)], "change_mse"])
        for group, n in (("primary", 420), ("cautious", 420), ("confirm", 420),
                         ("irregular", 160), ("retention", 220)):
            first = 2 if group == "irregular" else 1
            a, b = [[r for r in read(folder/"eval"/f"{v}-{group}.jsonl", v) if r["schedule"] >= first]
                    for v in versions]
            if len(a) != n or list(map(key, a)) != list(map(key, b)):
                raise ValueError(f"misaligned schedules for {group}")
            changes = []
            for x, y in zip(a, b, strict=True):
                diff = np.mean(np.square(y["rmse"])-np.square(x["rmse"]))
                changes.append(diff)
                pairs.writerow([group, *key(x)[:5], *x["rmse"], *y["rmse"], diff])
            def scores(rows):
                return dict(summarize(rows),
                            per_device=[summarize([r for r in rows if r["fold"] == i])["pooled"]
                                        for i in range(4)],
                            omit_device=[summarize([r for r in rows if r["fold"] != i])["pooled"]
                                         for i in range(4)])
            result[group] = dict(**{f"v{versions[0]}": scores(a), f"v{versions[1]}": scores(b)},
                                 better=int(np.sum(np.array(changes) < -1.e-8)),
                                 worse=int(np.sum(np.array(changes) > 1.e-8)))
    return result


def audit(folder, weights, version):
    archive = digest(ROOT/"dist"/f"lora_ver{version}.zip")
    uri = load(weights)["uri"]
    out = usage(folder, version, folder/"fleet", weights)
    total = 0
    for run, n in (("initial", 3), (f"a-{version}", 10), ("fleet", 22), ("fleet-sparse", 10)):
        source = folder/run
        sdk = source/"sdk" if run.startswith("fleet") else source
        if (sdk/"zip.sha256").read_text() != archive:
            raise ValueError("archive mismatch")
        calls, rounds = lines(source/"calls.jsonl"), lines(sdk/"rounds.jsonl")
        if len(calls) != n or len(rounds) != n:
            raise ValueError("incomplete SDK run")
        for call, row in zip(calls, rounds, strict=True):
            decision, = row["calls"]
            assert row["state_saved"] and row["policy"] == f"lora_ver{version}"
            assert not call.get("replayed") and call["model"] == uri
            assert decision["raw"] == call["raw"][:600]
            assert not row["fallback_reason"]
            assert json.loads(call["messages"][-1]["content"]) == decision["observation"]
            assert len(row["results"]) <= 1
            total += 1
    out.update(receipts=total, sampler_sha256=fingerprint(uri),
               sdk=load(folder/"fleet-sdk.json"),
               sparse_stages=lines(folder/"fleet-sparse/sdk/scores.jsonl"),
               sparse_final=lines(folder/"fleet-sparse/sdk/last.jsonl"))
    return out


if __name__ == "__main__":
    cli = ArgumentParser()
    for k in ("folder", "previous", "weights"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--v22", action="store_true", help="compare v21 and v22")
    args = cli.parse_args()
    old, new = (21, 22) if args.v22 else (20, 21)
    for name, result in [("paired", compare(args.folder, (old, new))),
                         ("scorecard", {f"v{old}": audit(args.previous, args.weights, old),
                                        f"v{new}": audit(args.folder, args.weights, new)})]:
        (args.folder/(name+".json")).write_text(json.dumps(result, allow_nan=False, indent=2)+"\n")
