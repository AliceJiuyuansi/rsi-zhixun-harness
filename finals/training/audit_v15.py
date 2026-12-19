"""Validate sampler identity, prompt-to-adoption trace and parent continuity."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path

from compare_v15 import ROOT, load
from trace_v14 import trace


def inspect(folder, uri, sparse, policy="lora_ver15"):
    sdk = folder/"sdk"
    rounds = load(sdk/"rounds.jsonl")
    calls = load(folder/"calls.jsonl")
    scores = load(sdk/"scores.jsonl")
    sha = (sdk/"zip.sha256").read_text()
    assert sha+f"  {policy}.zip" in (ROOT/"SHA256SUMS").read_text().splitlines()
    assert len(calls) == len(rounds) == (10 if sparse else 22)
    assert len(scores) == (5 if sparse else 11)
    out = {}
    for task in ("C" if sparse else "ABC"):
        group = [r for r in rounds if r["dataset"] == task]
        data = [r for r in scores if r["task"] == task]
        n = sum(v["n"] for v in data)
        value = (data[0]["macro_f1"] if task == "A" else
                 math.sqrt(sum(v["rmse"]**2*v["n"] for v in data)/n))
        out[task] = dict(n=n, value=value, counts=dict(Counter(r["outcome"] for r in group)),
                         trained=sum(r["completed_trial_steps"] > 0 for r in group),
                         first_hold=sum(r["outcome"] == "active_hold" and
                                        not r["calls"][0]["observation"].get("retry") for r in group))
    out["usage"] = dict(tokens=sum(r["input"]+r["output"] for r in calls),
                        fallback=sum(bool(r["fallback_reason"]) for r in rounds),
                        replayed=sum(bool(r.get("replayed")) for r in calls))
    details = list(trace(folder))
    for call, r, record in zip(calls, rounds, details, strict=True):
        assert call["model"] == uri
        assert json.loads(call["messages"][-1]["content"]) == r["calls"][0]["observation"]
        assert r["policy"] == policy and r["state_saved"]
        if r["outcome"] == "active_hold":
            assert not r["results"] and r["active_decision"] and not r["fallback_reason"]
        review = r["results"].get(r["choice"], {}).get("review", {})
        if review and r["model_adopted"]:
            assert review["passed"] and math.isclose(r["host_metric"], record["val_trial"],
                                                     rel_tol=1.e-5, abs_tol=1.e-5)
        record.update(active=r["active_decision"], replayed=bool(call.get("replayed")),
                      retry=bool(r["calls"][0]["observation"].get("retry")),
                      gate=json.dumps(review, allow_nan=False))
    return out, details


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("weights", "dense", "sparse", "private_csv"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--v16", action="store_true")
    parser.add_argument("--v17", action="store_true")
    parser.add_argument("--v18", action="store_true")
    parser.add_argument("--v19", action="store_true")
    parser.add_argument("--v20", action="store_true")
    parser.add_argument("--v21", action="store_true")
    parser.add_argument("--v22", action="store_true")
    args = parser.parse_args()
    policy = "lora_ver22" if args.v22 else "lora_ver21" if args.v21 else "lora_ver20" if args.v20 else "lora_ver19" if args.v19 else "lora_ver18" if args.v18 else "lora_ver17" if args.v17 else "lora_ver16" if args.v16 else "lora_ver15"
    uri = json.loads(args.weights.read_bytes())["uri"]
    dense, a = inspect(args.dense, uri, False, policy)
    sparse, b = inspect(args.sparse, uri, True, policy)
    with args.private_csv.open("x", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(a[0]))
        writer.writeheader()
        writer.writerows(a+b)
    print(json.dumps(dict(dense=dense, sparse=sparse), indent=2))
