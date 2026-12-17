"""Verify paired dev inference against candidate results without publishing private raw rows."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import selector


def compare(panel, reference, candidate):
    raw = (panel / "meta.json").read_bytes()
    digest = sha256(raw).hexdigest()
    audit = json.loads((panel / "audit.json").read_bytes())
    rows = json.loads(raw)
    assert audit == dict(sha256=digest, count=len(rows), policy="lora_ver6")
    dev = {r["id"]: r for r in rows if r["split"] == "dev"}
    assert len(dev) == sum(r["split"] == "dev" for r in rows)
    pair = []
    for file in (reference, candidate):
        records = list(map(json.loads, file.read_text().splitlines()))
        log = {r["id"]: r for r in records}
        assert len(log) == len(records) and log.keys() == dev.keys()
        assert len({r["model"] for r in records}) == 1
        for key, r in log.items():
            p = dev[key]
            assert r["task"] == p["task"] and r["target"] == p["label"]
            assert r["panel"] == digest and r["prompt"] == p["prompt"]
            assert sha256(selector.dump(selector.transfer_messages(p["obs"])).encode()).hexdigest() == p["prompt"]
            choices = p["obs"]["choices"]
            action, error = selector.parse(r["raw"], choices)
            if error:
                action = next(iter(choices))
            assert (action, error) == (r["choice"], r["fallback"])
            assert r["effective"] == p["effective"][action] and r["before"] == p["before"]
        pair.append(log)
    for task in "BC":
        ids = [i for i, row in dev.items() if row["task"] == task]
        def summary(log):
            return dict(hits=sum(log[i]["choice"] == log[i]["target"] and not log[i]["fallback"] for i in ids),
                        fallback=sum(bool(log[i]["fallback"]) for i in ids),
                        effective=mean(log[i]["effective"] for i in ids))
        print(json.dumps(dict(task=task, count=len(ids), before=mean(dev[i]["before"] for i in ids),
                              oracle=mean(min(dev[i]["effective"].values()) for i in ids),
                              changed=sum(pair[0][i]["choice"] != pair[1][i]["choice"] for i in ids),
                              reference=summary(pair[0]), candidate=summary(pair[1]))))


if __name__ == "__main__":
    parser = ArgumentParser()
    for name in ("panel", "reference", "candidate"):
        parser.add_argument(name, type=Path)
    compare(**vars(parser.parse_args()))
