"""Interleave complete B entry points in independent workers on the same CPU."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from multiprocessing import get_context
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import process_time_ns
from types import SimpleNamespace
from zipfile import ZipFile
import numpy as np

from replay_transfer import ROOT


def worker(pipe, args, version):
    archive = ROOT/"dist"/f"lora_ver{version}.zip"
    digest = sha256(archive.read_bytes()).hexdigest()
    assert f"{digest}  {archive.name}" in (ROOT/"SHA256SUMS").read_text().splitlines()
    with TemporaryDirectory() as temp:
        root = Path(temp)
        with ZipFile(archive) as z:
            z.extractall(root)
        sys.path.insert(0, str(root/"src"))
        from baselines.data import read_dataset, json_value
        from baselines.model import Model
        from evidence import TrainingSplit
        from contest_submission import predict
        import drift
        import signals
        data = args.data/"B"/"public"
        initial = Model.load(args.checkpoints/"fit-B"/"checkpoint.npz")
        fit = TrainingSplit(read_dataset(data/"train.jsonl", "regression", [], extend=True))
        model = signals.fit(initial, fit, signals.PLANS["B"]["A2"])
        t = TrainingSplit(projected=True, x=drift.project(model, fit["x"][-60:]), y=fit["y"][-60:],
                          new=np.ones(60, bool), sha256="pair")
        updated = signals.fit(model, t, drift.ADAPT["B"]["A2"])
        records = [json_value(row)["inputs"] for row in (data/"validation.jsonl").read_bytes().splitlines()]
        jobs = []
        for name, m in [("initial", model), ("updated", updated)]:
            m.save(root/(name+".npz"))
            context = {"artifact": {"checkpoint_paths": [name+".npz"]}}
            items = [SimpleNamespace(inputs=x, task="regression", context=context) for x in records]
            predict(items[0], root)
            jobs.append(items)
        pipe.send((len(records), digest))
        while True:
            job = pipe.recv()
            if job is None:
                return
            i, start, stop = job
            batch = jobs[i][start:stop]
            tick = process_time_ns()
            out = [predict(s, root)["value"] for s in batch]
            pipe.send(((process_time_ns()-tick)/1.e9, out))


def compare(args):
    ctx = get_context("spawn")
    processes, pipes = [], []
    try:
        for v in (19, 20):
            conn, other = ctx.Pipe()
            proc = ctx.Process(target=worker, args=(other, args, v))
            proc.start()
            other.close()
            processes.append(proc)
            pipes.append(conn)
        sizes, hashes = zip(*(p.recv() for p in pipes))
        assert sizes[0] == sizes[1]
        report = dict(n=sizes[0], archives=hashes)
        for i, name in enumerate(("initial", "updated")):
            sums, ratios, errors = [0., 0.], [], []
            for j, block in enumerate(np.array_split(np.arange(sizes[0]), 28)):
                results = {}
                for v in ((0,1) if j%2 == 0 else (1,0)):
                    pipes[v].send((i, block[0], block[-1]+1))
                    results[v] = pipes[v].recv()
                    sums[v] += results[v][0]
                a, b = results[0][1], results[1][1]
                np.testing.assert_allclose(a, b, rtol=1.e-10, atol=1.e-8)
                errors.append(float(np.max(np.abs(np.subtract(a,b)))))
                ratios.append(results[1][0]/results[0][0])
            report[name] = dict(times=sums, median_ratio=median(ratios),
                                faster=sum(r < 1 for r in ratios), blocks=len(ratios),
                                max_error=max(errors))
        print(json.dumps(report, allow_nan=False))
    finally:
        for conn in pipes:
            try:
                conn.send(None)
            except (BrokenPipeError, OSError):
                pass
        for proc in processes:
            proc.join(10)
            if proc.is_alive():
                proc.terminate()


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("checkpoints", type=Path)
    compare(p.parse_args())
