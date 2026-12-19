"""Ten SDK rounds on expanding A training / validation prefixes, no private data."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import process_time
from zipfile import ZipFile

from evaluate_v15 import service
from replay_transfer import ROOT, append


def run(args, temp, proc):
    archive = ROOT/"dist"/f"lora_ver{args.version}.zip"
    digest = sha256(archive.read_bytes()).hexdigest()
    if f"{digest}  {archive.name}" not in (ROOT/"SHA256SUMS").read_text().splitlines():
        raise ValueError("release mismatch")
    with ZipFile(archive) as z:
        z.extractall(temp)
    sys.path.insert(0, str(temp/"src"))
    import baselines
    baselines.__path__.append(str(ROOT/"src/baselines"))
    from baselines.model import Model
    from baselines.data import read_dataset
    from baselines.train import train_run, metrics
    from replay_host import LocalRun
    source = args.data/"A"
    train, val = [temp/(k+".jsonl") for k in ("train", "validation")]
    files = {p:(source/"public"/p.name).read_bytes().splitlines(keepends=True) for p in (train, val)}
    expected = json.loads(Path(args.weights).read_bytes())["uri"] if proc else None
    (args.output/"zip.sha256").write_text(digest)

    def choose(frame):
        if proc is None:
            options = json.loads(frame["messages"][-1]["content"])["choices"]
            return "balanced" if "balanced" in options else "hold"
        print(json.dumps([frame["messages"]]), file=proc.stdin, flush=True)
        item = json.loads(proc.stdout.readline())
        assert item["messages"] == frame["messages"] and item["model"] == expected
        append(args.output/"calls.jsonl", item)
        return item["raw"]

    for i in range(5):
        for path, lines in files.items():
            fraction = (6+i)/10 if args.partial else (16+i)/20
            path.write_bytes(b"".join(lines[:int(len(lines)*fraction)]))
        if i == 0:
            train_run(str(source/"baselines/configs/A.json"), train, val, temp/"fit")
            host = LocalRun(temp, "A", args.version, temp/"fit/checkpoint.npz", train, val)
        for _ in range(2):
            start = process_time()
            r = host.step(choose)["configuration"]
            elapsed = process_time() - start
            assert len(host.queries) == 1 and len(host.candidates) <= 1 and r["state_saved"]
            assert r["policy"] == archive.stem
            append(args.output/"rounds.jsonl", dict(r, cpu=elapsed))
        selected = Model.load(host.parent)
        validation = read_dataset(val, "classification", selected.meta["classes"],
                                  extend="signal_v5" in selected.meta)
        scores = metrics(selected, validation)
        append(args.output/"scores.jsonl", dict(stage=i+1, n=len(validation["y"]), **scores))
        print(i+1, scores, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("version", choices=("16","17","18","19", "20", "21", "22"))
    for name in ("weights", "tokenizer", "python"):
        parser.add_argument("--"+name)
    parser.add_argument("--partial", action="store_true", help="start at 60%, including a missing class")
    parser.add_argument("--execute", action="store_true", help="enable paid calls")
    args = parser.parse_args()
    args.policy = "live" if args.execute else "fixed"
    if args.execute and not args.weights:
        parser.error("live comparison needs --weights")
    args.output.mkdir(parents=True, exist_ok=False)
    with service(args) as proc, TemporaryDirectory() as tmp:
        run(args, Path(tmp), proc)
