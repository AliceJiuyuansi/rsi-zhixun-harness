"""Reconcile training receipts, deployed prompts and resource accounting."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random
import sys

from replay_transfer import ROOT

sys.path.insert(0, str(ROOT / "src"))
import selector


def load(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(row) for row in path.read_text().splitlines()]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def fingerprint(text):
    return sha256(text.encode()).hexdigest()


def training(folder, name):
    run = folder/name
    cfg = load(run/"config.json")
    audit = load(folder/"risk/audit.json")
    receipt = load(folder/"samplers"/name/"record.json")
    assert cfg["source"] == audit["sha256"] == digest(folder/"risk/meta.json")
    assert audit["trials_sha256"] == digest(folder/"panel/trials.jsonl")
    assert cfg["archive"] == audit["archive"]
    for file, checksum in receipt["hashes"].items():
        assert digest(run/file) == checksum
    states = lines(folder/"panel/trials.jsonl")
    assert len({r["prompt"] for r in states}) == len(states)
    # Re-render with the release code, including the missing-recall fix.
    for row in states:
        prompt = selector.transfer_messages(row["obs"])
        assert fingerprint(selector.dump(prompt)) == row["prompt"]
    rows = load(folder/"risk/meta.json")
    subset = [r for r in rows if r["split"] == "train"]
    assert [r["id"] for r in subset] == cfg["ids"]
    assert len(subset) == audit["train"] and len(rows)-len(subset) == audit["dev"]
    assert not {r["id"] for r in rows if r["split"] == "dev"}.intersection(cfg["ids"])
    assert {r["prompt"] for r in subset} <= {r["prompt"] for r in states if r["split"] == "train"}
    steps = lines(run/"train.jsonl")
    assert len(steps) == receipt["steps"]
    history = []
    for e in range(cfg["epochs"]):
        batch = [r for r in steps if r["epoch"] == e]
        order = list(range(len(subset)))
        random.Random(cfg["seed"]+e).shuffle(order)
        assert [i for step in batch for i in step["ids"]] == [cfg["ids"][j] for j in order]
        assert all(r["supervised"] == r["metrics"]["token_count"] for r in batch)
        tokens = sum(r["supervised"] for r in batch)
        assert tokens == cfg["supervised"]
        mean = sum(r["metrics"]["loss_sum"] for r in batch)/tokens
        history.append(dict(epoch=e+1, steps=len(batch), supervised=tokens, cross_entropy=mean))
    return dict(name=name, created=receipt["created"], history=history, trials=len(states),
                subjects=dict(Counter(r["task"] for r in subset)), dev=audit["dev"],
                inputs=cfg["input_tokens"]*cfg["epochs"], training_archive=cfg["archive"],
                panel=cfg["source"], trace=digest(run/"train.jsonl"),
                run=fingerprint(receipt["run_id"]), checkpoint=fingerprint(receipt["checkpoint_id"]),
                uri=fingerprint(receipt["sampler_uri"]))


def usage(folder, version, controller, weights):
    archive = digest(ROOT/"dist"/f"lora_ver{version}.zip")
    a = folder/f"a-{version}"
    assert archive == (a/"zip.sha256").read_text() == (controller/"sdk/zip.sha256").read_text()
    rows = lines(a/"rounds.jsonl") + lines(controller/"sdk/rounds.jsonl")[2:]
    calls = lines(a/"calls.jsonl") + lines(controller/"calls.jsonl")[2:]
    assert len(calls) == len(rows) == 30
    assert [(r["dataset"], r["round"]) for r in rows] == [(k,i) for k in "ACB" for i in range(1,11)]
    uri = load(weights)["uri"]
    for r, call in zip(rows, calls, strict=True):
        assert call["model"] == uri and not call.get("replayed")
        assert r["policy"] == f"lora_ver{version}" and r["state_saved"]
        decision, = r["calls"]
        assert decision["raw"] == call["raw"][:600]
        assert fingerprint(selector.dump(call["messages"])) == decision["input_sha256"]
        assert r["choice"] in r["allowed"]
        if r["model_adopted"]:
            assert r["results"][r["choice"]]["source"] == decision["call_id"]
            assert not r["fallback_reason"]
    return dict(archive=archive, inputs=sum(c["input"] for c in calls),
                outputs=sum(c["output"] for c in calls),
                tokens=sum(c["input"]+c["output"] for c in calls),
                cpu={k:sum(r["cpu"] for r in rows if r["dataset"] == k) for k in "ABC"},
                cpu_total=sum(r["cpu"] for r in rows),
                fallbacks=sum(bool(r["fallback_reason"]) for r in rows),
                validation_A=[r["macro_f1"] for r in lines(a/"scores.jsonl")],
                adopted={k:[r["round"] for r in rows if r["dataset"]==k and r["model_adopted"]]
                         for k in "ABC"},
                final=lines(controller/"sdk/last.jsonl"), stages=lines(controller/"sdk/scores.jsonl")[1:])


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("name")
    cli.add_argument("previous", type=Path, help="v16 direct SDK directory")
    cli.add_argument("weights16", type=Path)
    args = cli.parse_args()
    root = args.folder
    print(json.dumps(dict(training=training(root,args.name),
                          v16=usage(root,16,args.previous,args.weights16),
                          v17=usage(root,17,root/"guard",root/args.name/"weights.json")),
                     indent=2, allow_nan=False))
