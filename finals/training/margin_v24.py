"""Select informative C decisions using training-only downstream loss margins."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


def select(rows):
    keep, groups = [], {}
    for row in rows:
        obs = row["obs"]
        if row["split"] != "train" or row["task"] != "C" or obs["signal"] != "update":
            keep.append(row)
            continue
        errors = row["effective"]
        winner = row["label"]
        second = min(v for a, v in errors.items() if a != winner)
        # Saturate the preference for large absolute changes at one cycle.
        gain = second-errors[winner]
        priority = min(1., gain)*gain/max(.1, second)
        if gain > 0.:
            groups.setdefault((tuple(obs["choices"]), winner), []).append((priority, row))
    for (options, action), group in sorted(groups.items()):
        # Keep the high-margin examples within each action and retry menu.
        cap = 30 if len(options) == 3 else 10
        keep.extend(r for _, r in sorted(group, key=lambda item: -item[0])[:cap])
    return keep


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source = (args.panel/"meta.json").read_bytes()
    audit = json.loads((args.panel/"audit.json").read_bytes())
    if audit["policy"] != "lora_ver24" or audit["sha256"] != sha256(source).hexdigest():
        raise ValueError("unknown label source")
    rows = select(json.loads(source))
    meta = (json.dumps(rows, ensure_ascii=False, allow_nan=False)+"\n").encode()
    counts = Counter("-".join([r["split"], r["task"], r["obs"]["signal"], r["label"]]) for r in rows)
    audit.update(parent=audit["sha256"], counts=counts, sha256=sha256(meta).hexdigest())
    args.output.mkdir(mode=0o700, exist_ok=False)
    (args.output/"audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    (args.output/"meta.json").write_bytes(meta)
    print(counts)
