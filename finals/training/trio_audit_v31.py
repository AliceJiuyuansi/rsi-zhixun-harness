"""Reconcile v31 training, actual samplings, and A/C invariance against v30."""
from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
from types import SimpleNamespace

from audit_folds_v22 import audit as audit_folds
from context_v21 import packaged_selector
from report_v17 import digest, lines, load
from trio_audit_v29 import check_live, check_training
from trio_panel_v31 import validate


def fingerprint(row):
    if "checkpoint" in row:
        return row["checkpoint"]
    if row["model_adopted"]:
        return row["results"][row["choice"]]["sha256"]
    return row["parent_sha256"]


def paired(left, right):
    if len(left) != len(right) or left[0]["parent_sha256"] != right[0]["parent_sha256"]:
        raise ValueError("different starting points")
    counts = Counter()
    for a, b in zip(left, right, strict=True):
        if (a["round"], a["train_sha256"], a["validation_sha256"]) != (
                b["round"], b["train_sha256"], b["validation_sha256"]):
            raise ValueError("different release schedule")
        for k in ("choice", "selected", "model_adopted"):
            counts[k] += int(a[k] == b[k])
        counts["prompt"] += int(a["calls"][0]["input_sha256"] == b["calls"][0]["input_sha256"])
        counts["checkpoint"] += int(fingerprint(a) == fingerprint(b))
    return counts


def check_calls(calls, rounds, uri):
    if not calls or len(calls) != len(rounds):
        raise ValueError("missing SDK replies")
    for c, r in zip(calls, rounds, strict=True):
        actual, = r["calls"]
        if (c["model"] != uri or c.get("replayed") or actual["raw"] != c["raw"][:600]
                or json.loads(c["messages"][-1]["content"]) != actual["observation"]
                or len(r["results"]) > 1 or not r["state_saved"] or r["choice"] not in r["allowed"]):
            raise ValueError("inconsistent round receipt")
    return sum(c["input"] + c["output"] for c in calls)


def evaluate_c(reference, live, weights):
    results = {}
    uri = load(weights)["uri"]
    for mode in ("native", "brief"):
        metrics = audit_folds(live/mode, weights, versions=(31,))["lora_ver31"]
        counts, scores = Counter(), 0
        for i in range(4):
            a = reference/mode/f"v30-{i}"/"sdk"
            b = live/mode/f"v31-{i}"/"sdk"
            if (a/"fold.jsonl").read_bytes() != (b/"fold.jsonl").read_bytes():
                raise ValueError("different held device or future rows")
            left, right = lines(a/"rounds.jsonl"), lines(b/"rounds.jsonl")
            ref_calls = lines(a.parent/"calls.jsonl")
            calls = lines(b.parent/"calls.jsonl")
            check_calls(calls, right, uri)
            counts["sent"] += sum(r["messages"] == c["messages"]
                                  for r, c in zip(ref_calls, calls, strict=True))
            counts.update(paired(left, right))
            equal = [lines(a/k) == lines(b/k) for k in ("scores.jsonl", "last.jsonl")]
            scores += int(all(equal))
        metrics.update(matches=counts, exact_folds=scores)
        results[mode] = metrics
    return results


def b_diagnostics(rows, samples):
    response = {s["id"]: s for s in samples}
    groups = {}
    for row in rows:
        if row["split"] != "dev" or row["task"] != "B":
            continue
        chosen = response[row["id"]]["choice"]
        risks = row["effective"]
        category = "retry" if row["obs"].get("failed") else row["obs"]["signal"]
        groups.setdefault(category, []).append((chosen, row["label"], risks))
    report = {}
    for k, group in groups.items():
        n = len(group)
        report[k] = dict(n=n, hits=sum(c == y for c, y, _ in group),
                         actions=Counter(c for c, _, _ in group),
                         targets=Counter(y for _, y, _ in group),
                         selected=sum(r[c] for c, _, r in group)/n,
                         hold=sum(r["A8"] for _, _, r in group)/n,
                         oracle=sum(min(r.values()) for _, _, r in group)/n)
    return report


def run(args):
    panel = args.folder/"panel"
    adapter = args.folder/args.name
    receipt = load(args.folder/"receipts"/args.name/"record.json")
    live = args.folder/("live-"+args.name)
    selector, archive = packaged_selector(31)
    meta, trace, uri, result = check_training(panel, adapter, receipt, archive, "lora_ver31")
    if (trace["oracle"] != digest(args.oracle) or load(args.oracle)["archive"] != archive
            or trace["source_b"] != digest(args.bpanel)
            or trace["prior"] != digest(args.prior/"meta.json")):
        raise ValueError("inconsistent oracle or supervision lineage")
    def ac(data):
        return [r for r in data if r["task"] in ("A", "C")]
    if ac(meta) != ac(load(args.prior/"meta.json")):
        raise ValueError("A/C supervision changed")
    for row in meta:
        validate(selector, row)
    result["archive"] = archive
    result["oracle"] = trace["oracle"]
    result.update(check_live(SimpleNamespace(live=live, run=adapter, ab_reference=args.reference/"ab"),
                             meta, selector, uri))
    ref_ab = load(args.reference/"ab/private.json")
    cur_ab = load(live/"ab/private.json")
    ab_calls = lines(live/"ab/calls.jsonl")
    ref_calls = lines(args.reference/"ab/calls.jsonl")
    for i, task in enumerate(("A", "B")):
        trace = cur_ab[task]["rounds"]
        result[task]["matches"] = paired(ref_ab[task]["rounds"], trace)
        calls = ab_calls[i*10:(i+1)*10]
        result[task]["matches"]["sent"] = sum(
            r["messages"] == c["messages"] for r, c in zip(ref_calls[i*10:(i+1)*10], calls, strict=True))
        result[task]["tokens"] = check_calls(calls, trace, uri)
        result[task]["steps"] = sum(r["completed_trial_steps"] for r in trace)
        result[task]["choices"] = [r["choice"] for r in trace]
        result[task]["adopted"] = [r["round"] for r in trace if r["model_adopted"]]
    result["C"] = evaluate_c(args.reference, live, adapter/"weights.json")
    for key, task in (("full", "C"), ("bearing", "B")):
        calls, rounds = lines(live/key/"calls.jsonl"), lines(live/key/"rounds.jsonl")
        if len(calls) != 2 or any(r["policy"] != "lora_ver31" for r in rounds):
            raise ValueError("missing full-source probe")
        source = load(args.oracle)["source"] if task == "B" else load(panel/"audit.json")["data"]
        if any(r["train_sha256"] != source for r in rounds):
            raise ValueError("oracle and full-source probe use different training data")
        result[task]["full"] = dict(choices=[r["choice"] for r in rounds],
                                    adopted=[r["model_adopted"] for r in rounds],
                                    fallback=sum(bool(r["fallback_reason"]) for r in rounds),
                                    tokens=check_calls(calls, rounds, uri))
        if task == "C":
            result[task]["full"]["matches"] = paired(lines(args.reference/key/"rounds.jsonl"), rounds)
            ref = lines(args.reference/key/"calls.jsonl")
            result[task]["full"]["matches"]["sent"] = sum(
                r["messages"] == c["messages"] for r, c in zip(ref, calls, strict=True))
    result["B"]["diagnostics"] = b_diagnostics(meta, lines(adapter/"sampler.jsonl"))
    result["A_unchanged"] = all(n == 10 for n in result["A"]["matches"].values()) and result["A"]["predictions"]
    result["C_unchanged"] = all(
        result["C"][mode]["exact_folds"] == 4 and all(n == 40 for n in result["C"][mode]["matches"].values())
        for mode in ("native", "brief")) and all(n == 2 for n in result["C"]["full"]["matches"].values())
    return result


if __name__ == "__main__":
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for name in ("folder", "prior", "reference", "oracle", "bpanel"):
        cli.add_argument(name, type=Path)
    cli.add_argument("name")
    print(json.dumps(run(cli.parse_args()), allow_nan=False, indent=2))
