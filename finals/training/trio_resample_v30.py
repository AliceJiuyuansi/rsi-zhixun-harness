"""Select strong counterfactual decisions without inspecting the dev menu."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
from shutil import copyfile

from trio_panel_v30 import VERSION, digest, ROOT

LIMITS = {
    "contrast": {"A7": 100, "A0": 36, "A8": 36, "retry": 8},
    "conservative": {"A7": 104, "A0": 16, "A8": 16, "retry": 5},
    "focused": {"A7": 66, "A0": 12, "A8": 12, "retry": 3},
}


def retain(rows, limits):
    """Prefer larger regret and keep diverse training engine combinations."""
    chosen = set()
    buckets = defaultdict(lambda: defaultdict(list))
    for row in rows:
        obs, key = row["obs"], row["id"]
        if row["task"] != "C" or row["split"] != "train" or obs["signal"] != "update":
            chosen.add(key)
            continue
        score, label = row["effective"], row["label"]
        runner = min(v for k, v in score.items() if k != label)
        gain = (runner-score[label])/max(runner, 1.e-8)
        # Do not mistake gate ties with hold for informative refusals.
        if gain <= 1.e-6:
            continue
        group = ("retry-"+label) if obs.get("failed") else label
        unit = key.split("-")[1]
        buckets[group][unit].append((gain, key))
    for group, by_source in buckets.items():
        count = limits.get(group, limits["retry"])
        ranked = [(i, -gain, key) for bucket in by_source.values()
                  for i, (gain, key) in enumerate(sorted(bucket, reverse=True))]
        chosen.update(key for _, _, key in sorted(ranked)[:count])
    selected = [r for r in rows if r["id"] in chosen]
    retries = [dict(r, id=r["id"]+"-repeat") for r in selected
               if r["task"] == "B" and r["split"] == "train" and r["obs"].get("failed")]
    if len(retries) != 12:
        raise ValueError("unexpected B retry panel")
    return selected + retries


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("panel", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--strategy", choices=LIMITS, default="contrast")
    args = cli.parse_args()
    audit = json.loads((args.panel/"audit.json").read_bytes())
    meta = (args.panel/"meta.json").read_bytes()
    if (audit["policy"] != VERSION or audit.get("resample")
            or digest(meta) != audit["sha256"]
            or digest((args.panel/"traces.json").read_bytes()) != audit["trace_sha256"]
            or digest((ROOT/"dist"/(VERSION+".zip")).read_bytes()) != audit["archive"]):
        raise ValueError("expected the original ver30 panel")
    selected = retain(json.loads(meta), LIMITS[args.strategy])
    payload = (json.dumps(selected, ensure_ascii=False, allow_nan=False)+"\n").encode()
    counts = Counter("-".join([r["split"], r["task"], r["obs"]["signal"], r["label"]])
                     for r in selected)
    audit.update(resample=dict(parent=audit["sha256"], strategy=args.strategy, cap=LIMITS[args.strategy]),
                 repeat_b_retries=12, sha256=digest(payload), counts=counts)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2)+"\n")
    (args.output/"meta.json").write_bytes(payload)
    copyfile(args.panel/"traces.json", args.output/"traces.json")
    print(json.dumps(counts, ensure_ascii=False))


if __name__ == "__main__":
    main()
