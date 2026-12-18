"""Check a saved LoRA against its actual supervised batches and inference receipt."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import random


def read(p):
    return json.loads(p.read_bytes())


def lines(p):
    return [json.loads(s) for s in p.read_text().splitlines()]


def digest(text):
    return sha256(text.encode()).hexdigest()


def audit(root, panel, run, name):
    folder = root/"samplers"/name
    receipt = read(folder/"record.json")
    cfg = read(folder/"config.json")
    assert receipt["label"] == name and cfg["policy"] == "lora_ver14"
    assert cfg["archive"] == (root/run/"sdk/zip.sha256").read_text()
    for file, expected in receipt["hashes"].items():
        assert sha256((folder/file).read_bytes()).hexdigest() == expected
    raw = (root/panel/"meta.json").read_bytes()
    assert sha256(raw).hexdigest() == cfg["source"]
    rows = json.loads(raw)
    assert len({r["prompt"] for r in rows}) == len(rows)
    train = [r for r in rows if r["split"] == "train"]
    dev = [r for r in rows if r["split"] == "dev"]
    assert [r["id"] for r in train] == cfg["ids"]
    assert all(r["label"] in r["obs"]["choices"] for r in train)
    steps = lines(folder/"train.jsonl")
    assert receipt["steps"] == len(steps)
    epochs = []
    for epoch in range(cfg["epochs"]):
        group = [r for r in steps if r["epoch"] == epoch]
        order = cfg["ids"].copy()
        random.Random(cfg["seed"]+epoch).shuffle(order)
        batches = [(i,order[i:i+cfg["batch"]]) for i in range(0,len(order),cfg["batch"])]
        assert batches == [(r["offset"],r["ids"]) for r in group]
        assert all(r["run"] == receipt["run_id"] and r["supervised"] == r["metrics"]["token_count"]
                   for r in group)
        count = sum(r["supervised"] for r in group)
        assert count == cfg["supervised"]
        loss = sum(r["supervised"]*r["metrics"]["loss_mean"] for r in group)/count
        epochs.append(dict(epoch=epoch+1, steps=len(group), supervised=count, loss=loss))
    assert sum(e["steps"] for e in epochs) == len(steps)
    prompts = lines(root/run/"dev.jsonl")
    calls = lines(root/run/"calls.jsonl")
    assert len(calls) == 22 and len(prompts) == len(dev)
    assert all(r["model"] == receipt["sampler_uri"] for r in prompts+calls)
    assert [(r["id"],r["prompt"]) for r in dev] == [(r["id"],r["prompt"]) for r in prompts]
    return dict(label=name, saved=receipt["created"], model=cfg["model"], rank=cfg["rank"],
                epochs=epochs, seed=cfg["seed"], batch=cfg["batch"], lr=cfg["lr"],
                input_tokens=cfg["input_tokens"]*cfg["epochs"], archive=cfg["archive"],
                source=cfg["source"], train=dict(Counter(r["task"] for r in train)), dev=len(dev),
                checkpoint_sha256=digest(receipt["checkpoint_id"]), sampler_sha256=digest(receipt["sampler_uri"]),
                run_sha256=digest(receipt["run_id"]), trace=receipt["hashes"]["train.jsonl"])


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("root", type=Path)
    cli.add_argument("panel")
    cli.add_argument("run")
    cli.add_argument("name")
    print(json.dumps(audit(**vars(cli.parse_args())), indent=2))
