"""Second ver29 panel: keep joint wins and the strongest reasons to override them."""
from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
from shutil import copyfile

from trio_panel_v29 import VERSION, digest, ROOT


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("panel", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--repeat-b-retries", action="store_true",
                     help="give every training-only B retry a second draw")
    args = cli.parse_args()
    audit = json.loads((args.panel/"audit.json").read_bytes())
    meta = (args.panel/"meta.json").read_bytes()
    if (audit["policy"] != VERSION or audit.get("resample")
            or digest(meta) != audit["sha256"]
            or digest((args.panel/"traces.json").read_bytes()) != audit["trace_sha256"]
            or digest((ROOT/"dist"/(VERSION+".zip")).read_bytes()) != audit["archive"]):
        raise ValueError("expected the original ver29 panel")
    rows = json.loads(meta)
    retain = set()
    alternatives = {"A8": [], "A0": [], "retry": []}
    for row in rows:
        obs = row["obs"]
        if (row["task"] != "C" or row["split"] != "train" or obs["signal"] != "update"
                or row["label"] == "A7"):
            retain.add(row["id"])
            continue
        score = row["effective"]
        if obs.get("failed"):
            if row["label"] != "A8":
                retain.add(row["id"])
                continue
            group = "retry"
        else:
            group = row["label"]
        # Counterfactual advantage over the next-best deployed choice.
        # Dropping ties prevents failed trials from oversampling hold.
        winner = score[row["label"]]
        runner = min(v for k, v in score.items() if k != row["label"])
        gain = (runner-winner)/max(runner, 1.e-8)
        if gain > 0.:
            alternatives[group].append((gain, row["id"]))
    cap = {"A8": 12, "A0": 10, "retry": 6}
    for group, items in alternatives.items():
        retain.update(uid for _, uid in sorted(items, reverse=True)[:cap[group]])
    selected = [r for r in rows if r["id"] in retain]
    if args.repeat_b_retries:
        # Preserve the original class proportions and targets. No diagnostic
        # example can enter this additional training pass.
        extra = [dict(r, id=r["id"]+"-repeat") for r in selected
                 if r["task"] == "B" and r["split"] == "train" and r["obs"].get("failed")]
        if len(extra) != 12:
            raise ValueError("unexpected number of B training retries")
        selected.extend(extra)
        audit["repeat_b_retries"] = len(extra)
    payload = (json.dumps(selected, ensure_ascii=False, allow_nan=False)+"\n").encode()
    counts = Counter("-".join([r["split"], r["task"], r["obs"]["signal"], r["label"]])
                     for r in selected)
    audit.update(resample=dict(parent=audit["sha256"], cap=cap), sha256=digest(payload), counts=counts)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2)+"\n")
    (args.output/"meta.json").write_bytes(payload)
    copyfile(args.panel/"traces.json", args.output/"traces.json")
    print(json.dumps(counts, ensure_ascii=False))


if __name__ == "__main__":
    main()
