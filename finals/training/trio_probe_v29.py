"""Verify the first B or C decision on the full public source using the packaged SDK entry."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from context_v21 import contextual
from evaluate_v15 import service
from replay_transfer import ROOT, append


def run(args, tmp):
    audit = json.loads((args.panel/"audit.json").read_bytes())
    policy = audit["policy"]
    if policy not in ("lora_ver29", "lora_ver30", "lora_ver31", "lora_ver32"):
        raise ValueError("unexpected release")
    archive = ROOT/"dist"/(policy+".zip")
    digest = sha256(archive.read_bytes()).hexdigest()
    raw = (args.panel/"meta.json").read_bytes()
    if (f"{digest}  {archive.name}" not in (ROOT/"SHA256SUMS").read_text().splitlines()
            or digest != audit["archive"] or audit["sha256"] != sha256(raw).hexdigest()):
        raise ValueError("ZIP and training panel must match")
    row = None
    if args.task == "C":
        row, = [r for r in json.loads(raw) if r["id"] == "full-init-None"]
    with ZipFile(archive) as z:
        z.extractall(tmp)
    sys.path.insert(0, str(tmp/"src"))
    import baselines
    baselines.__path__.append(str(ROOT/"src/baselines"))
    from baselines.train import train_run
    from replay_host import LocalRun
    import selector

    data = args.data/args.task
    train, val = (data/"public"/f"{k}.jsonl" for k in ("train", "validation"))
    source = "sha256:"+sha256(train.read_bytes()).hexdigest()
    if row and source != audit["data"]:
        raise ValueError("C training source mismatch")
    train_run(str(data/f"baselines/configs/{args.task}.json"), train, val, tmp/"fit")
    args.version = "v"+policy.removeprefix("lora_ver")
    args.policy = "live" if args.execute else "dry"
    if args.execute:
        uri = json.loads(args.weights.read_bytes())["uri"]
    with service(args) as proc:
        for arm in ("native", "brief"):
            def choose(frame):
                msgs = frame["messages"]
                if row and sha256(selector.dump(msgs).encode()).hexdigest() != row["prompt"]:
                    raise ValueError("full-fleet prompt mismatch")
                if not args.execute:
                    if row:
                        return selector.names(row["obs"])[row["label"]]
                    choices = json.loads(msgs[-1]["content"])["choices"]
                    return next(name for name in choices if name != "hold")
                sent = msgs if arm == "native" else contextual(msgs)
                print(json.dumps([sent]), file=proc.stdin, flush=True)
                reply = json.loads(proc.stdout.readline())
                if reply["messages"] != sent or reply["model"] != uri:
                    raise ValueError("sampler or prompt mismatch")
                append(args.output/"calls.jsonl", reply)
                return reply["raw"]

            folder = tmp/arm
            folder.mkdir()
            host = LocalRun(folder, args.task, args.policy, tmp/"fit/checkpoint.npz", train, val)
            rec = host.step(choose)["configuration"]
            if (rec["policy"] != policy or not rec["state_saved"] or len(rec["results"]) > 1
                    or len(rec["calls"]) != 1 or rec["train_sha256"] != source):
                raise ValueError("inconsistent SDK round")
            append(args.output/"rounds.jsonl", rec)
            print(json.dumps(dict(arm=arm, mode=args.policy, label=row["label"] if row else None,
                                  actual=rec["choice"],
                                  adopted=rec["model_adopted"], fallback=rec["fallback_reason"])))


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "panel", "output"):
        cli.add_argument(name, type=Path)
    for name in ("weights", "tokenizer", "python"):
        cli.add_argument("--"+name, type=Path)
    cli.add_argument("--task", choices=("C", "B"), default="C")
    cli.add_argument("--execute", action="store_true", help="make two paid sampler calls")
    args = cli.parse_args()
    if args.execute and not all((args.weights, args.python, args.tokenizer)):
        cli.error("live probe requires --weights --python --tokenizer")
    args.output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory() as folder:
        run(args, Path(folder))


if __name__ == "__main__":
    main()
