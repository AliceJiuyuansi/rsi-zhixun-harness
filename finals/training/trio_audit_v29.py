"""Produce a redacted report from the private ver29/ver30 SFT, SDK and oracle receipts."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import random

import numpy as np

from audit_folds_v22 import audit as audit_folds
from context_v21 import packaged_selector
from report_v17 import digest, lines, load


def check_training(panel, run, record, archive, policy="lora_ver29"):
    audit, cfg = load(panel/"audit.json"), load(run/"config.json")
    meta, traces = load(panel/"meta.json"), load(panel/"traces.json")
    if not (audit["policy"] == cfg["policy"] == policy
            and audit["archive"] == cfg["archive"] == archive
            and audit["sha256"] == cfg["source"] == digest(panel/"meta.json")
            and audit["trace_sha256"] == digest(panel/"traces.json")):
        raise ValueError("training inputs do not match the release")
    weights = load(run/"weights.json")
    if (weights["uri"] != record["sampler_uri"] or weights["run"] != record["run_id"]
            or record["label"] != run.name or record["rank"] != cfg["rank"]
            or any(digest(run/key) != sha for key, sha in record["hashes"].items())):
        raise ValueError("registered sampler mismatch")
    train = [r for r in meta if r["split"] == "train"]
    ids = [r["id"] for r in train]
    steps = lines(run/"train.jsonl")
    if ids != cfg["ids"] or len(steps) != record["steps"]:
        raise ValueError("training example mismatch")
    losses = []
    for epoch in range(cfg["epochs"]):
        group = [s for s in steps if s["epoch"] == epoch]
        order = ids.copy()
        random.Random(cfg["seed"]+epoch).shuffle(order)
        if ([r["offset"] for r in group] != list(range(0, len(ids), cfg["batch"]))
                or [i for r in group for i in r["ids"]] != order
                or sum(r["supervised"] for r in group) != cfg["supervised"]
                or any(r["run"] != weights["run"] or r["metrics"]["token_count"] != r["supervised"]
                       for r in group)):
            raise ValueError("epoch receipts inconsistent with the shuffled panel")
        losses.append(sum(r["metrics"]["loss_mean"]*r["supervised"] for r in group)/cfg["supervised"])
    return meta, traces, weights["uri"], dict(samples=len(ids), steps=len(steps), loss=losses,
                                              created=record["created"], sha256=audit["sha256"])


def check_oracle(path, traces, archive, policy="lora_ver29"):
    oracle = load(path)
    cold = [t for t in traces if "early_sparse" in t]
    if (oracle["archives"][policy] != archive
            or [t["held"] for t in cold] != [[0], [1], [2], [3]]):
        raise ValueError("oracle archive or device mismatch")
    compared = 0
    for i, row in enumerate(cold):
        for k, modes in row["early_sparse"].items():
            for mode, errors in zip(("early", "sparse"), modes, strict=True):
                for stage, mse in zip(("S1", "frozen_S2"), errors, strict=True):
                    table = oracle["modes"][mode][stage]["metrics"]
                    expected = table["starter" if k == "A8" else k]["per_device_rmse"][i]
                    np.testing.assert_allclose(expected**2, mse, rtol=1.e-8, atol=1.e-8)
                    compared += 1
    return compared


def check_live(args, meta, selector, uri):
    baseline = load(args.ab_reference/"private.json")
    actual = load(args.live/"ab/private.json")
    result = {}
    for task in "AB":
        a, b = actual[task], baseline[task]
        rounds = a["rounds"]
        if len(rounds) != 10 or any(r["fallback_reason"] for r in rounds):
            raise ValueError("invalid A/B live replay")
        result[task] = dict(samples=a["samples"], predictions=a["predictions"] == b["predictions"])
        for key in ("choice", "checkpoint", "model_adopted"):
            result[task][key] = [r[key] for r in rounds] == [r[key] for r in b["rounds"]]
    calls = lines(args.live/"ab/calls.jsonl")
    probe = lines(args.live/"full/calls.jsonl")
    full = lines(args.live/"full/rounds.jsonl")
    row, = [r for r in meta if r["id"] == "full-init-None"]
    messages = selector.transfer_messages(row["obs"])
    if (len(calls) != 20 or len(probe) != 2 or len(full) != 2
            or any(r["model"] != uri for r in calls+probe)
            or probe[0]["messages"] != messages
            or any(r["calls"][0]["raw"] != p["raw"] or p["messages"][-1] != messages[-1]
                   for r, p in zip(full, probe, strict=True))):
        raise ValueError("live sampler mismatch")
    result["full"] = dict(target=row["label"], choices=[r["choice"] for r in full],
                          adopted=[r["model_adopted"] for r in full],
                          fallback=sum(bool(r["fallback_reason"]) for r in full))
    dev = {r["id"]: r for r in meta if r["split"] == "dev"}
    samples = lines(args.run/"sampler.jsonl")
    if ({r["id"] for r in samples} != dev.keys() or len(samples) != len(dev)
            or any(r["model"] != uri or r["prompt"] != dev[r["id"]]["prompt"]
                   or r["target"] != dev[r["id"]]["label"] for r in samples)):
        raise ValueError("development receipts mismatch")
    result["dev"] = {}
    for task in "ABC":
        subset = [r for r in samples if r["task"] == task]
        result["dev"][task] = dict(n=len(subset), hits=sum(r["choice"] == r["target"] for r in subset),
                                   fallback=sum(bool(r["fallback"]) for r in subset))
    return result


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for key in ("panel", "run", "record", "live", "ab_reference", "oracle"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    policy = load(args.panel/"audit.json")["policy"]
    if policy not in ("lora_ver29", "lora_ver30"):
        raise ValueError("unrecognized policy")
    version = int(policy.removeprefix("lora_ver"))
    selector, archive = packaged_selector(version)
    meta, traces, uri, result = check_training(args.panel, args.run, load(args.record), archive, policy)
    result["oracle_pairs"] = check_oracle(args.oracle, traces, archive, policy)
    result.update(check_live(args, meta, selector, uri))
    result.update(audit_folds(args.live/"native", args.run/"weights.json", versions=(version,)))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
