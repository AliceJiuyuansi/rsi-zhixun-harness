"""Validate private training receipts and report only aggregate policy performance."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from statistics import mean

from panel_v34 import digest, selector


def read(path):
    return json.loads(path.read_bytes())


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def audit(panel, run, archive, spot36=False):
    meta = read(panel/"audit.json")
    cfg = read(run/"config.json")
    weights = read(run/"weights.json")
    rows = read(panel/"meta.json")
    assert digest(archive.read_bytes()) == cfg["archive"] == meta["archive"]
    assert digest((panel/"meta.json").read_bytes()) == cfg["source"] == meta["sha256"]
    train = [r for r in rows if r["split"] == "train"]
    dev = {r["id"]: r for r in rows if r["split"] == "dev"}
    assert [r["id"] for r in train] == cfg["ids"]
    assert not set(cfg["ids"]).intersection(dev)
    assert not {r["prompt"] for r in train}.intersection(r["prompt"] for r in dev.values())
    assert all(not r["id"].startswith("c-3-") for r in train if r["task"] == "C")
    assert all(r["id"].startswith("c-3-") for r in dev.values() if r["task"] == "C")
    for r in rows:
        prompt = selector.dump(selector.transfer_messages(r["obs"]))
        assert digest(prompt.encode()) == r["prompt"] and r["label"] in r["obs"]["choices"]
    uri = weights["uri"]
    assert uri.startswith(f"trio://{weights['run']}/sampler_weights/") and uri.endswith("/"+run.name)
    assert any(x["path"] == uri and x["checkpoint_type"] == "sampler"
               for x in weights["checkpoints"]["checkpoints"])
    history = lines(run/"train.jsonl")
    assert all(r["run"] == weights["run"] for r in history)
    losses = []
    for i in range(cfg["epochs"]):
        batches = [r for r in history if r["epoch"] == i]
        assert sorted(v for b in batches for v in b["ids"]) == sorted(cfg["ids"])
        assert sum(r["supervised"] for r in batches) == cfg["supervised"]
        losses.append(sum(r["metrics"]["loss_mean"]*r["supervised"] for r in batches)/cfg["supervised"])
    if spot36:
        from spot_v36 import sample
        assert meta["policy"] in ("lora_ver36", "lora_ver37", "lora_ver38", "lora_ver39", "lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52")
        dev = {r["id"]: r for r in sample(rows)}
    calls = lines(run/("sampler-spot.jsonl" if spot36 else "sampler.jsonl"))
    assert len(calls) == len(dev) and {c["id"] for c in calls} == dev.keys()
    if spot36:
        for c in calls:
            row = dev[c["id"]]
            assert c["model"] == uri and c["prompt"] == row["prompt"]
            assert c["choice"] in row["obs"]["choices"]
        return dict(archive=meta["archive"], panel=meta["sha256"], rank=cfg["rank"],
                    steps=len(history), examples=len(train), epochs=cfg["epochs"],
                    supervised=cfg["supervised"], epoch_loss=losses, spot=len(calls),
                    fallback=sum(bool(c["fallback"]) for c in calls),
                    decisions=[dict(task=c["task"], choice=c["choice"], raw=c["raw"],
                                    target=c["target"]) for c in calls])
    risks, counts = [], Counter()
    for call in calls:
        r = dev[call["id"]]
        assert call["model"] == uri and call["prompt"] == r["prompt"]
        assert call["choice"] in r["obs"]["choices"]
        if r["task"] != "C" or r["obs"]["signal"] != "update" or r["obs"].get("failed"):
            continue
        costs = r["effective"]
        counts[call["choice"]] += 1
        if "A14" in costs:
            # A precommitted arrival-then-local policy on the same parents.
            risks.append(dict(policy=costs[call["choice"]], best=min(costs.values()),
                              arrival_then_local=costs["A14"], **{k:v for k,v in costs.items() if k != "A14"}))
        elif meta["policy"] in ("lora_ver36", "lora_ver37", "lora_ver38", "lora_ver39", "lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52"):
            risks.append(dict(policy=costs[call["choice"]], best=min(costs.values()),
                              arrival_then_local=costs["A9"], **costs))
        else:
            risks.append(dict(policy=costs[call["choice"]], best=min(costs.values()), **costs))
    return dict(archive=meta["archive"], panel=meta["sha256"], rank=cfg["rank"], steps=len(history),
                examples=len(train), epochs=cfg["epochs"], supervised=cfg["supervised"],
                epoch_loss=losses, dev=len(calls), fallback=sum(bool(c["fallback"]) for c in calls),
                actions=counts, risk={k: mean(r[k] for r in risks) for k in risks[0]})


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--spot36", action="store_true")
    for param in ("panel", "run", "archive"):
        parser.add_argument(param, type=Path)
    print(json.dumps(audit(**vars(parser.parse_args())), indent=2, allow_nan=False))
