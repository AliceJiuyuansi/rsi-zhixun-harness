"""Audit a real or scripted v15 session using the contest SDK and the release ZIP."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import tempfile

from replay_transfer import ROOT, append, replay


@contextmanager
def service(args):
    if args.policy != "live":
        yield None
        return
    if not (args.execute and args.python and args.tokenizer):
        raise ValueError("live runs need --execute, --python and --tokenizer")
    # Reuse the service process only. The v14 evaluation panel is never opened.
    command = [args.python, "-Bu", str(ROOT/"training/evaluate_v14.py"), str(args.data),
               "-", args.tokenizer, args.python, "-", "--execute", "--serve"]
    version = str(getattr(args, "version", "")).lstrip("v")
    if version in ("22", "23", "24", "25", "26", "27", "28", "29", "30", "31", "32", "34"):
        command.append("--short-retry")
    if version in ("21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31", "32", "34"):
        command.append("--short-c")
    if version in ("36", "37", "38", "39", "40", "41", "42", "43", "44", "45", "46", "47", "48", "49", "50", "51", "52"):
        command.extend(["--short-c", "--short-retry", "--short-hold"])
    if args.weights:
        command.extend(["--weights", args.weights])
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            yield proc
        finally:
            proc.stdin.close()
        if proc.wait(timeout=30):
            raise RuntimeError("sampling process failed")


def run(args):
    prior = []
    if args.reuse:
        model = json.loads(Path(args.weights).read_bytes())["uri"] if args.weights else "Qwen/Qwen3.5-4B"
        prior = list(map(json.loads, (args.reuse/"calls.jsonl").read_text().splitlines()))
        assert all(r["model"] == model for r in prior)
    with service(args) as proc, tempfile.TemporaryDirectory() as temp:
        def choose(frame):
            messages = frame["messages"]
            if proc:
                cached = prior.pop(0) if prior else None
                if cached and cached["messages"] == messages:
                    reply = dict(cached, replayed=True)
                else:
                    print(json.dumps([messages]), file=proc.stdin, flush=True)
                    reply = json.loads(proc.stdout.readline())
                assert reply["messages"] == messages
                append(args.output/"calls.jsonl", reply)
                return reply["raw"]
            obs = json.loads(messages[-1]["content"])
            options = obs["choices"]
            action = {"A":"balanced", "B":"forward", "C":"fusion"}[obs["task"]]
            if obs.get("signal") == "update":
                action = "track" if obs["task"] == "B" else "envelope"
                if args.policy == "probe" and obs["task"] == "C":
                    action = "blend"
                if args.policy == "hold":
                    action = "hold"
            return {"choice": action if action in options else "hold"}

        replay(args.data, args.version, args.output/"sdk", Path(temp), args.tail, choose, sparse=args.sparse)
    raw = (args.output/"sdk/rounds.jsonl").read_text()
    rounds = list(map(json.loads, raw.splitlines()))
    assert len(rounds) == (10 if args.sparse else 22)
    for i,r in enumerate(rounds):
        if r["outcome"] in ("active_hold", "invalid_hold", "forward_hold"):
            assert r["parent_id"] == r["selected_id"] and not r["model_adopted"]
        if r["outcome"] == "active_hold":
            assert r["choice"] == "A8" and len(r["allowed"]) > 1
            assert r["completed_trial_steps"] == 0 and not r["results"]
            if i+1 < len(rounds) and rounds[i+1]["dataset"] == r["dataset"]:
                nxt = rounds[i+1]
                if r["train_sha256"] == nxt["train_sha256"]:
                    assert nxt["allowed"] == ["A8"] and nxt["retained_decision"]
                else:
                    assert not nxt.get("retained_decision") and len(nxt["allowed"]) > 1
        if r["outcome"] == "forward_hold":
            review = r["results"][r["choice"]]["review"]
            assert review["validation"] and not review["passed"] and r["completed_trial_steps"]
        if r["signal"] == "update" and r["model_adopted"]:
            assert r["results"][r["choice"]]["review"]["passed"]
        if args.policy == "hold" and r["signal"] == "update":
            assert r["outcome"] == "active_hold"
    if args.policy == "probe" and args.sparse:
        first = rounds[2]
        assert first["choice"] == "A2" and first["completed_trial_steps"]
        if args.version == "v15":
            assert first["outcome"] == "forward_hold"
    print("audited", len(rounds), "rounds")


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    cli.add_argument("--version", choices=["v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v34", "v35", "v36"], default="v15")
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--sparse", action="store_true")
    cli.add_argument("--tail", type=int, default=390, choices=[390,780])
    cli.add_argument("--policy", choices=["live", "fixed", "probe", "hold"], required=True)
    cli.add_argument("--reuse", type=Path, help="offline only, identical round, sampler, messages and decoding")
    cli.add_argument("--weights")
    cli.add_argument("--tokenizer")
    cli.add_argument("--python")
    cli.add_argument("--execute", action="store_true", help="enable paid service calls")
    run(cli.parse_args())
