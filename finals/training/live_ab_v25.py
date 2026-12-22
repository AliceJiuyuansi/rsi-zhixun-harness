"""Audit the shared sampler on A and B with the unmodified ZIP prompts."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from unittest.mock import patch

import check_ab_v23 as checks
from evaluate_v15 import service
from replay_transfer import ROOT, append


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for key in ("data", "output", "weights", "tokenizer", "python"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--execute", action="store_true", required=True, help="20 paid sampler calls")
    cli.add_argument("--version", type=int, choices=(25, 28, 29, 30, 31, 32, 33, 34, 35, 36, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52), default=25)
    args = cli.parse_args()
    archive = ROOT/"dist"/f"lora_ver{args.version}.zip"
    args.version, args.policy = f"v{args.version}", "live"
    digest = sha256(archive.read_bytes()).hexdigest()
    if f"{digest}  {archive.name}" not in (ROOT/"SHA256SUMS").read_text().splitlines():
        raise ValueError("unverified archive")
    uri = json.loads(args.weights.read_bytes())["uri"]
    args.output.mkdir(parents=True, exist_ok=False)
    with service(args) as proc:
        def choose(frame):
            messages = frame["messages"]
            print(json.dumps([messages]), file=proc.stdin, flush=True)
            response = json.loads(proc.stdout.readline())
            if response["messages"] != messages or response["model"] != uri:
                raise ValueError("mismatched sampler response")
            append(args.output/"calls.jsonl", response)
            return response["raw"]

        with patch.object(checks, "choose", choose):
            traces = checks.worker(archive, args.data)
    calls = list(map(json.loads, (args.output/"calls.jsonl").read_text().splitlines()))
    assert len(calls) == 20
    summary = dict(archive=digest)
    for task, trace in traces.items():
        steps = trace["rounds"]
        for step in steps:
            call = calls.pop(0)
            assert step["calls"][0]["raw"] == call["raw"] and not step["fallback_reason"]
            assert step["calls"][0]["observation"] == json.loads(call["messages"][-1]["content"])
        summary[task] = dict(adopted=[r["round"] for r in steps if r["model_adopted"]],
                             actions=[r["choice"] for r in steps], samples=trace["samples"],
                             validations=[r.get("appended_validation") for r in steps])
    (args.output/"private.json").write_text(json.dumps(traces, allow_nan=False)+"\n")
    (args.output/"summary.json").write_text(json.dumps(summary, allow_nan=False, indent=2)+"\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
