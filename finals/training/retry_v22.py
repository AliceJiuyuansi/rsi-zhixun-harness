"""Compare B retry protocol on the two pre-existing development retries."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path

from context_v21 import BRIEF, contextual, measure, packaged_selector, summary


def jobs(panel, releases):
    raw = (panel/"meta.json").read_bytes()
    audit = json.loads((panel/"audit.json").read_bytes())
    if (audit["policy"] != "lora_ver20" or audit["archive"] != packaged_selector(20)[1]
            or audit["sha256"] != sha256(raw).hexdigest()):
        raise ValueError("panel and v20 archive mismatch")
    rows = [r for r in json.loads(raw) if r["split"] == "dev" and r["task"] == "B"
            and r["obs"].get("failed")]
    if len({r["prompt"] for r in rows}) != len(rows) or len(rows) != 2:
        raise ValueError("expected two distinct dev retries")
    for row in rows:
        for v, (selector, digest) in releases.items():
            obs = dict(row["obs"], robust=True)
            messages = selector.transfer_messages(obs)
            if v == 21 and sha256(selector.dump(messages).encode()).hexdigest() != row["prompt"]:
                raise ValueError("v21 should reproduce the recorded B prompt")
            mapping = {selector.names(obs)[k]: k for k in obs["choices"]}
            brief = BRIEF.replace("寿命预测", "回归预测")
            for arm, msgs in (("plain", messages), ("brief", contextual(messages, brief))):
                yield dict(version=v, archive=digest, dev_prompt=row["prompt"], arm=arm,
                           budget=10 if v == 22 else 40, messages=msgs, mapping=mapping)


if __name__ == "__main__":
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for key in ("panel", "tokenizer", "weights", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--execute", action="store_true", help="issue eight paid PyTRiO calls")
    args = cli.parse_args()
    releases = {v: packaged_selector(v) for v in (21, 22)}
    tasks = list(jobs(args.panel, releases))
    if args.execute:
        results = []
        with args.output.open("x") as f:
            for r in measure(args, tasks, releases):
                print(json.dumps(r, ensure_ascii=False, allow_nan=False), file=f, flush=True)
                results.append(r)
        print(json.dumps(summary(results, (21, 22)), allow_nan=False))
    else:
        print(json.dumps(dict(calls_planned=len(tasks))))
