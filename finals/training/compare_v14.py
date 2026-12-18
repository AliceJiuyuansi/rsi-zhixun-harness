"""Audit matched prompts and host trajectories. Only aggregates leave the private log."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def rms(values):
    return math.sqrt(sum(x*x for x in values)/len(values))


def summarize(root, run, panel):
    folder = root/run
    trace = lines(folder/"sdk/rounds.jsonl")
    scores = lines(folder/"sdk/scores.jsonl")
    final = lines(folder/"sdk/last.jsonl")
    calls = lines(folder/"calls.jsonl")
    dev = lines(folder/"dev.jsonl")
    assert len(trace) == len(calls) == 22 and len(dev) == len(panel) == 25
    assert len({r["model"] for r in calls+dev}) == 1
    for r, a in zip(trace, calls):
        call, = r["calls"]
        assert call["raw"] == a["raw"][:600] and call["choice"] == r["choice"]
        assert r["state_saved"] and len(r["results"]) <= 1
        if r["model_adopted"]:
            assert r["completed_trial_steps"] > 0 and r["choice"] in r["results"]
    for a,b in zip(dev,panel):
        assert (a["id"], a["prompt"]) == (b["id"], b["prompt"])
        assert a["effective"] == b["effective"][a["choice"]]
        assert a["target"] == b["label"]
    for task in "ABC":
        group = [r for r in trace if r["dataset"] == task]
        stages = [r for r in scores if r["task"] == task]
        test = [r for r in dev if r["task"] == task]
        reg = task != "A"
        assert len(stages) == (5 if reg else 1)
        total = sum(r["n"] for r in stages)
        score = (math.sqrt(sum(r["n"]*r["rmse"]**2 for r in stages)/total) if reg
                 else stages[0]["macro_f1"])
        raw = [q for q,r in zip(calls, trace) if r["dataset"] == task]
        yield dict(model=run, task=task, n=total, metric="RMSE" if reg else "macro_F1",
                   rolling=score, last=next((r["rmse"] for r in final if r["task"] == task), ""),
                   **{"S"+str(i): r.get("rmse", "") for i,r in enumerate(stages,1)},
                   decisions=len(group), fallback=sum(bool(r["calls"][0]["fallback"]) for r in group),
                   trained=sum(r["completed_trial_steps"] > 0 for r in group),
                   adopted=sum(r["model_adopted"] for r in group),
                   tokens=sum(q["input"]+q["output"] for q in raw),
                   dev=len(test), dev_match=sum(r["choice"] == r["target"] for r in test),
                   dev_fallback=sum(bool(r["fallback"]) for r in test),
                   dev_loss_rms=rms([r["effective"] for r in test]))


def oracle(path):
    rows = [r for r in lines(path) if r["schedule"]]
    assert len(rows) == 420
    decisions = [d for r in rows for d in r["alternatives"]]
    assert len(decisions) == 1680
    old = [min(d[k] for k in ("hold", "A0", "A7")) for d in decisions]
    new = [min(d.values()) for d in decisions]
    return dict(trajectory=rms([v for r in rows for v in r["rmse"]]),
                old=math.sqrt(sum(old)/len(old)), expanded=math.sqrt(sum(new)/len(new)),
                improved=sum(y < x for x,y in zip(old,new)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("runs", nargs="+")
    args = parser.parse_args()
    raw = (args.root/"panel/meta.json").read_bytes()
    audit = json.loads((args.root/"panel/audit.json").read_text())
    assert hashlib.sha256(raw).hexdigest() == audit["sha256"]
    dev = [r for r in json.loads(raw) if r["split"] == "dev"]
    rows = []
    for name in args.runs:
        assert (args.root/name/"sdk/zip.sha256").read_text() == audit["archive"]
        rows.extend(summarize(args.root, name, dev))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
    writer.writeheader()
    writer.writerows(rows)
    for path in sorted((args.root/"oracle").glob("A*.jsonl")):
        if path.stat().st_size:
            print(path.name, oracle(path), file=sys.stderr)
