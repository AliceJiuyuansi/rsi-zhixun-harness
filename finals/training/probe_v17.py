"""Audit first decisions with the complete public files and official CPU starting points."""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from evaluate_v15 import service
from replay_transfer import ROOT, append


def probe(args, tmp):
    z = ROOT/"dist"/f"lora_ver{args.version}.zip"
    checksum = sha256(z.read_bytes()).hexdigest()
    assert f"{checksum}  {z.name}" in (ROOT/"SHA256SUMS").read_text().splitlines()
    (args.output/"zip.sha256").write_text(checksum)
    with ZipFile(z) as archive:
        archive.extractall(tmp)
    # The fresh process should load the exact submitted modules.
    sys.path.insert(0,str(tmp/"src"))
    import baselines
    baselines.__path__.append(str(ROOT/"src/baselines"))
    from replay_host import LocalRun
    from baselines.data import json_value, read_dataset
    from baselines.model import Model
    from baselines.train import metrics
    from baselines.predict import predict
    import numpy as np
    uri = json.loads(Path(args.weights).read_bytes())["uri"]
    with service(args) as proc:
        def decide(frame):
            print(json.dumps([frame["messages"]]), file=proc.stdin, flush=True)
            reply = json.loads(proc.stdout.readline())
            assert reply["messages"] == frame["messages"] and reply["model"] == uri
            append(args.output/"calls.jsonl", reply)
            return reply["raw"]

        for task in "CAB":
            work, src = tmp/task, args.data/task/"public"
            work.mkdir()
            train, val = src/"train.jsonl", src/"validation.jsonl"
            initial = args.checkpoints/f"fit-{task}"/"checkpoint.npz"
            host = LocalRun(work, task, "v"+args.version, initial, train, val)
            r = host.step(decide)["configuration"]
            append(args.output/"rounds.jsonl", r)
            assert len(host.queries)==1 and len(host.candidates)<=1 and r["state_saved"]
            selected = Model.load(host.parent)
            meta = selected.meta
            data = read_dataset(val, meta["task"], meta["classes"], extend="signal_v5" in meta)
            check = metrics(selected, data)
            batch = selected.predict(data["x"])
            with val.open() as source:
                for pos in range(12):
                    single = predict(selected, json_value(next(source))["inputs"])["outputs"]
                    values = [x["score"] for x in single] if task=="A" else single["value"]
                    np.testing.assert_allclose(values, batch[pos], atol=1.e-8, rtol=1.e-8)
            append(args.output/"scores.jsonl", dict(task=task, **check))
            print(task, r["choice"], r["outcome"], r["fallback_reason"], check, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser()
    for key in ("data","checkpoints","output"):
        parser.add_argument(key, type=Path)
    for key in ("weights", "tokenizer", "python"):
        parser.add_argument("--"+key, required=True)
    parser.add_argument("--execute",action="store_true",required=True)
    parser.add_argument("--version", choices=["17", "18", "19", "20", "21", "22"], default="17")
    args = parser.parse_args()
    args.policy = "live"
    args.output.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory() as temp:
        probe(args,Path(temp))
