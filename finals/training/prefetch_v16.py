"""Optional offline prefetch for paid v16 comparisons. Never shipped inside the ZIP."""
import argparse
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from evaluate_v15 import service
from replay_transfer import append, replay


def key(messages):
    return json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def prefetch(args, proc, index, path):
    # Schedule only the reference policy's states from the same ZIP.
    # When a sampled decision changes a parent, request its actual prompt.
    plan = {}
    for folder in args.plan:
        archive = (folder/"sdk/zip.sha256").read_text()
        for line in (folder/"sdk/rounds.jsonl").read_text().splitlines():
            r = json.loads(line)
            assert r["policy"] == "lora_ver16"
            obs = r["calls"][0]["observation"]
            # Use the actual runtime renderer. Reject even a one-byte mismatch.
            from selector import compact_policy, dump
            from hashlib import sha256
            methods = obs["choices"]
            if obs["signal"] == "update":
                methods = {k: None if v is None else {"strength": v} for k, v in methods.items()}
            elif obs["signal"] != "hold":
                methods = {k: None if v is None else {"param": v} for k, v in methods.items()}
            messages = compact_policy(obs, methods)
            messages[1]["content"] = dump(obs)
            assert sha256(dump(messages).encode()).hexdigest() == r["calls"][0]["input_sha256"]
            assert archive == args.digest
            if key(messages) not in index:
                plan[key(messages)] = messages
    pending = list(plan.values())
    for offset in range(0, len(pending), 3):
        batch = pending[offset:offset+3]
        print(json.dumps(batch), file=proc.stdin, flush=True)
        for message in batch:
            answer = json.loads(proc.stdout.readline())
            assert answer["messages"] == message and answer["model"] == args.uri
            append(path, answer)
            index[key(message)] = answer


def run(args):
    from hashlib import sha256
    from replay_transfer import ROOT
    args.digest = sha256((ROOT/"dist/lora_ver16.zip").read_bytes()).hexdigest()
    args.uri = json.loads(Path(args.weights).read_bytes())["uri"]
    args.policy = "live"
    path = args.output.with_suffix(".jsonl")
    index = {}
    if path.exists():
        for row in map(json.loads, path.read_text().splitlines()):
            assert row["model"] == args.uri
            index[key(row["messages"])] = row
    with service(args) as proc:
        from zipfile import ZipFile
        with TemporaryDirectory() as tmp:
            with ZipFile(ROOT/"dist/lora_ver16.zip") as source:
                source.extractall(tmp)
            sys.path.insert(0, str(Path(tmp)/"src"))
            prefetch(args, proc, index, path)
            sys.path.pop(0)
            for module in ("selector", "baselines.data", "baselines"):
                sys.modules.pop(module, None)
        for sparse in (False, True):
            folder = args.output.with_name(args.output.name + ("-sparse" if sparse else ""))
            def choose(frame):
                messages = frame["messages"]
                reply = index.get(key(messages))
                reused = reply is not None
                if not reused:
                    print(json.dumps([messages]), file=proc.stdin, flush=True)
                    reply = json.loads(proc.stdout.readline())
                    append(path, reply)
                    index[key(messages)] = reply
                assert reply["messages"] == messages and reply["model"] == args.uri
                append(folder/"calls.jsonl", dict(reply, replayed=reused))
                return reply["raw"]
            with TemporaryDirectory() as temp:
                replay(args.data, "v16", folder/"sdk", Path(temp), callback=choose, sparse=sparse)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--plan", nargs="+", type=Path, required=True)
    for name in ("weights", "python", "tokenizer"):
        parser.add_argument("--"+name, required=True)
    parser.add_argument("--execute", action="store_true")
    run(parser.parse_args())
