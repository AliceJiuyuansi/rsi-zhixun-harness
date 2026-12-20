"""Make one small batch of reference-quality examples per wear regime."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import os
import json

from panel_v34 import digest, selector


def build(src, out):
    audit = json.loads((src/"audit.json").read_bytes())
    body = (src/"meta.json").read_bytes()
    if audit["policy"] != "lora_ver35" or digest(body) != audit["sha256"]:
        raise ValueError("source panel is not verified")
    rows = []
    for r in json.loads(body):
        rows.append(r)
        o = r["obs"]
        if r["split"] != "train" or r["task"] != "C" or o["signal"] != "update" or o.get("failed"):
            continue
        regime = json.loads(selector.transfer_messages(o)[0]["content"])["regime"]
        key = r["label"]
        # Upweight supported, underrepresented actions. Never relabel a row,
        # repeat an uninformative tie with hold, or touch the development set.
        if (regime, key) not in {("faint", "A10"), ("terminal", "A11")}:
            continue
        cost = r["effective"]
        if cost[key] < cost["A8"] and cost[key] <= min(cost.values())*1.03+.01:
            rows.extend(dict(r, id=r["id"]+f"-support{i}") for i in range(2))
    data = (selector.dump(rows)+"\n").encode()
    train = [r for r in rows if r["split"] == "train"]
    audit.update(source=audit["sha256"], sha256=digest(data), train=len(train),
                 distribution=Counter(r["task"] for r in train),
                 targets=Counter(f"{r['obs']['signal']}-{r['label']}" for r in train if r["task"] == "C"))
    out.mkdir(parents=True, exist_ok=False)
    (out/"meta.json").write_bytes(data)
    (out/"audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    print(audit["train"], audit["targets"])


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    build(args.src, args.out)
