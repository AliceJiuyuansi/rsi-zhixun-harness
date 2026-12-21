"""Carry R7's A/B draws and C's train-only idle prompt into the v40 panel.

Run from finals with: python -B training/freeze_ab_v40.py R7 OUT
R7 holds R7.zip and policy/{audit,meta}.json. Only audited training-derived
metadata is read. Do not read trajectories, prediction logs or score reports.
"""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
R7_ZIP = "2b103f7cf2daad37a79d3cfb8a36e064667e19ed7ffaa9cc2ab56dc4098211d9"
R7_META = "4845bc39d2df17af83bc9c0c6944b3706d12931fd050e0c4f834f4ed15a567ec"
FROZEN = "3d3cf6323431a8a6c62ae3743e212c51a0094dcc3debadbf108501dd96f25d9a"
V40 = ROOT/"dist/lora_ver40.zip"


def release_sha(archive):
    stamp = sha256(archive.read_bytes()).hexdigest()
    if f"{stamp}  lora_ver40.zip" not in (ROOT/"SHA256SUMS").read_text().splitlines():
        raise ValueError("unregistered lora_ver40.zip digest")
    return stamp


def freeze(source, out):
    prior = json.loads((source/"policy/audit.json").read_bytes())
    data = (source/"policy/meta.json").read_bytes()
    if (sha256((source/"R7.zip").read_bytes()).hexdigest() != R7_ZIP
            or prior["archive"] != R7_ZIP or prior["sha256"] != R7_META
            or sha256(data).hexdigest() != R7_META):
        raise ValueError("R7 source panel or archive mismatch")
    stamp = release_sha(V40)
    # Encode with the archived controller actually being released. Each
    # frozen row already carries the hash of the original R7 messages.
    sys.path.insert(0, str(V40/"src"))
    import selector

    rows = [r for r in json.loads(data) if r["task"] in ("A", "B")
            or (r["task"] == "C" and r["obs"]["signal"] == "hold")]
    encoded = (selector.dump(rows)+"\n").encode()
    if sha256(encoded).hexdigest() != FROZEN:
        raise ValueError("R7 draw order, observations or labels changed")
    prompts = {}
    for r in rows:
        obs = r["obs"]
        key = sha256(selector.dump(selector.transfer_messages(obs)).encode()).hexdigest()
        if key != r["prompt"] or r["label"] not in obs["choices"]:
            raise ValueError(f"changed prompt or illegal label for {r['id']}")
        target = (r["split"], r["label"])
        if prompts.setdefault(key, target) != target:
            raise ValueError("prompt crosses splits or has conflicting labels")
    train = [r for r in rows if r["split"] == "train"]
    audit = dict(policy="lora_ver40", archive=stamp, sha256=FROZEN,
                 prior=R7_META, prior_archive=R7_ZIP,
                 train=len(train), dev=len(rows)-len(train),
                 distribution=Counter(r["task"] for r in train),
                 unique_prompts=len(prompts), unique_train=len({r["prompt"] for r in train}),
                 targets=Counter("-".join((r["task"], r["label"])) for r in train))
    out.mkdir(parents=True, exist_ok=False)
    (out/"meta.json").write_bytes(encoded)
    (out/"audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    print(json.dumps(audit))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    freeze(args.source, args.out)
