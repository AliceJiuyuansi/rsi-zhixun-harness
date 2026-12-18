"""Measure A feature reuse on increasing public splits in a fresh process per ZIP."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import process_time
from types import SimpleNamespace
from zipfile import ZipFile

from replay_transfer import ROOT


def run(args, tmp):
    version = args.version
    archive = ROOT/"dist"/f"lora_ver{version}.zip"
    digest = sha256(archive.read_bytes()).hexdigest()
    assert f"{digest}  {archive.name}" in (ROOT/"SHA256SUMS").read_text().splitlines()
    with ZipFile(archive) as src:
        src.extractall(tmp)
    sys.path.insert(0, str(tmp/"src"))
    from baselines.model import Model
    import signals
    meta = Model.load(args.checkpoints/"fit-A/checkpoint.npz").meta
    data = args.data/"A/public"
    paths = SimpleNamespace(train_path=tmp/"train", validation_path=tmp/"validation")
    inputs = [(p, (data/(p.name+".jsonl")).read_bytes().splitlines(keepends=True))
              for p in (paths.train_path, paths.validation_path)]
    for rep in range(3):
        state = tmp/f"states-{rep}"
        state.mkdir()
        for i in range(5):
            for path, rows in inputs:
                path.write_bytes(b"".join(rows[:len(rows)*(6+i)//10]))
            start = process_time()
            train, val = signals.splits(meta, paths, state)
            elapsed = process_time()-start
            result = sha256()
            for split in [train, val]:
                for field in ["x", "y"]:
                    result.update(split[field].tobytes())
            print(json.dumps(dict(version=version, rep=rep, phase=i, cpu=elapsed,
                                  hits=train["cache_hits"]+val["cache_hits"],
                                  bytes=sum(p.stat().st_size for p in state.iterdir()),
                                  sha256=result.hexdigest())))


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("data", type=Path)
    cli.add_argument("checkpoints", type=Path)
    cli.add_argument("version", choices=["15","16","17"])
    with TemporaryDirectory() as temp:
        run(cli.parse_args(), Path(temp))
