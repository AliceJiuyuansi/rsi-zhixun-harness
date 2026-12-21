"""Replay the first schedule's cold and first update prompts, with fixed parents."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys

from eval_live_v34 import sampler
from evaluate_v15 import service
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
import selector


def run(args):
    uri = sampler(args.weights)
    manifest = json.loads((args.replay/"manifest.json").read_bytes())
    stamp = json.loads((args.weights.parent/"config.json").read_bytes())["archive"]
    seed = manifest["jobs"][0]["seed"]
    batch = []
    for d in range(4):
        folder = args.replay/f"s{seed}-d{d}-v{args.version}"
        assert (folder/"zip.sha256").read_text().strip() == stamp
        rows = list(map(json.loads, (folder/"rounds.jsonl").read_text().splitlines()))
        for i in (0, 2):
            call = rows[i]["calls"][0]
            msg = [dict(role="user", content=selector.dump(call["observation"]))]
            assert sha256(selector.dump(msg).encode()).hexdigest() == call["input_sha256"]
            assert call["max_tokens"] == 10
            batch.append((d, i+1, call, msg))
    if not args.execute:
        return
    with args.output.open("x") as f, service(args) as proc:
        print(json.dumps([r[3] for r in batch]), file=proc.stdin, flush=True)
        for d, step, call, msg in batch:
            reply = json.loads(proc.stdout.readline())
            assert reply["messages"] == msg and reply["model"] == uri
            name, error = selector.parse_method(reply["raw"], call["mapping"])
            label = "A8" if error else call["mapping"][name]
            print(d, step, label, error, flush=True)
            print(json.dumps(dict(device=d, step=step, archive=stamp, reply=reply,
                                  choice=label, error=error)), file=f, flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("data", "replay", "weights", "python", "tokenizer", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--execute", action="store_true", help="eight billed PyTRiO samples")
    cli.add_argument("--version", choices=("37", "38", "39", "40"), default="37")
    cli.set_defaults(policy="live")
    run(cli.parse_args())
