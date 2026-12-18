"""Build a second train-only panel with squared-error exposure weighting."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


def build(source, out):
    audit = json.loads((source/"audit.json").read_bytes())
    raw = (source/"meta.json").read_bytes()
    assert audit["policy"] in ("lora_ver16", "lora_ver17", "lora_ver18", "lora_ver19", "lora_ver20") and sha256(raw).hexdigest() == audit["sha256"]
    initial = json.loads(raw)
    rows = [r for r in initial if r["split"] == "dev" or r["obs"]["signal"] != "update"]
    candidates = []
    for line in (source/"trials.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["split"] != "train" or row["obs"]["signal"] != "update":
            continue
        row.pop("trials")
        costs = row["effective"]
        row["risk"] = max(costs.values())**2 - min(costs.values())**2
        candidates.append(row)
    for task, size, retry_size in [("C", 84, 12), ("B", 32, 12)]:
        for retry, n in [(False, size), (True, retry_size)]:
            pool = [r for r in candidates if r["task"] == task and ("failed" in r["obs"]) == retry]
            pool.sort(key=lambda r: -r["risk"])
            # Retain the behavior policy for gaps inside the uncertainty
            # band. Use the measured winner for consequential decisions.
            margins = sorted(r["margin"] for r in pool)
            threshold = margins[len(pool)*3//4]
            anchor = "A8" if retry else "A7" if task == "C" else "A2"
            if audit["policy"] in ("lora_ver19", "lora_ver20") and task == "C" and not retry:
                # Include rare, successful transitions even at moderate exposure.
                rare = [r for r in pool if r["label"] == "A6" and
                        r["effective"]["A6"] < .94*r["effective"][anchor]][:10]
                pool = rare + [r for r in pool if r not in rare]
            for r in pool[:n]:
                losses = r["effective"]
                if (audit["policy"] in ("lora_ver19", "lora_ver20") and r["label"] == "A6"
                        and losses["A6"] < .94*losses[anchor]):
                    pass
                elif losses[anchor]-min(losses.values()) <= threshold:
                    r["label"] = anchor
                rows.append(r)
    assert len({r["prompt"] for r in rows}) == len(rows)
    out.mkdir(mode=0o700, exist_ok=False)
    meta = out/"meta.json"
    meta.write_text(json.dumps(rows, ensure_ascii=False, allow_nan=False))
    train = [r for r in rows if r["split"] == "train"]
    audit.update(source=audit["sha256"], sha256=sha256(meta.read_bytes()).hexdigest(), train=len(train),
                 trials_sha256=sha256((source/"trials.jsonl").read_bytes()).hexdigest())
    (out/"audit.json").write_text(json.dumps(audit))
    print(len(train), Counter((r["task"], r["label"]) for r in train))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    build(args.source, args.out)
