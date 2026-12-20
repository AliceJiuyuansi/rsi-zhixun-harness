"""Scripted B CPU comparison on verified ZIPs. Separate host validation from participant work."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import process_time
from unittest.mock import patch
from zipfile import ZipFile

import check_ab_v23 as checks


def components(data, checksum):
    """Check all v4 features and profile append and single-query paths separately."""
    import numpy as np
    from baselines.model import Model
    from baselines.data import read_dataset
    from baselines.predict import predict
    from evidence import TrainingSplit
    import drift
    import ims
    import signals

    signature = sha256()
    files = data/"B"/"public"
    result = dict(archive=checksum)
    for split, count in (("train", 62), ("validation", 16)):
        path = files/(split+".jsonl")
        opts = dict(model=None, lookup={})
        start = process_time()
        rows = read_dataset(path, "regression", [], ims._SCHEMA, extend=True, projection=opts)
        result[split] = process_time()-start
        signature.update(rows["x"].tobytes())
        signature.update(rows["y"].tobytes())
        signature.update(b"".join(opts["keys"]))
        blocks = path.read_bytes().splitlines(keepends=True)
        digest = "sha256:" + sha256(b"".join(blocks[:-count])).hexdigest()
        x = rows["x"][:-count]
        if split == "train":
            y = rows["y"][:-count]
            # For timing, fit the B spectral head from scratch on the training prefix.
            # The full SDK experiment above repeats the official starter training too.
            base = Model("regression", ims._SCHEMA, [], x[:, :8], y)
            base.meta["profile"] = "B"
            model = signals.fit(base, TrainingSplit(x=x, y=y, sha256=digest), signals.PLANS["B"]["A2"])
        old = dict(zip(opts["keys"][:-count], drift.project(model, x), strict=True))
        opts = dict(model=model, lookup=old, digest=digest)
        start = process_time()
        appended = read_dataset(path, "regression", [], ims._SCHEMA, extend=True, projection=opts)
        result[split+"_append"] = process_time()-start
        assert appended["cache_hits"] == len(old)
        assert appended["sha256"] == rows["sha256"] and appended["ids"] == rows["ids"]
        signature.update(appended["x"].tobytes())
        if split == "validation":
            inputs = [json.loads(b)["inputs"] for b in blocks]
            start = process_time()
            outcomes = np.asarray([predict(model, x)["outputs"]["value"] for x in inputs])
            result["single"] = process_time()-start
            signature.update(outcomes.tobytes())
            np.testing.assert_allclose(outcomes, model.predict(rows["x"]), atol=1e-8, rtol=1e-10)
    return dict(result, trace=signature.hexdigest())


def worker(data, version, micro, recorded=None):
    archive = checks.ROOT/"dist"/(version+".zip")
    checksum = sha256(archive.read_bytes()).hexdigest()
    if f"{checksum}  {archive.name}" not in (checks.ROOT/"SHA256SUMS").read_text().splitlines():
        raise ValueError("invalid release")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        with ZipFile(archive) as source:
            source.extractall(root)
        sys.path.insert(0, str(root/"src"))
        import baselines
        baselines.__path__.append(str(checks.ROOT/"src/baselines"))
        from replay_host import LocalRun
        from decision import VERSION
        assert VERSION == version
        if micro:
            return components(data, checksum)
        reference = json.loads(recorded.read_bytes())["B"] if recorded else None
        calls = iter(reference["rounds"]) if reference else None

        def from_record(frame):
            saved = next(calls)
            if frame != saved["request"]:
                raise ValueError("B input changed before replay of recorded sampler output")
            return saved["calls"][0]["raw"]

        choose = from_record if reference else checks.choose
        elapsed, host, split_times = [], [], []
        step = LocalRun.step
        send = LocalRun.write
        import drift
        splits = drift.splits

        def measure_splits(*args, **kwargs):
            start = process_time()
            train, val = splits(*args, **kwargs)
            split_times.append(process_time()-start)
            return train, val

        def timed(instance, callback):
            start = process_time()
            result = step(instance, callback)
            elapsed.append(process_time()-start)
            return result

        def account(instance, line):
            # The local host re-evaluates the entire validation set on submit.
            # Keep that check intact and count it separately from model code.
            if '"candidate_request"' not in line:
                return send(instance, line)
            start = process_time()
            value = send(instance, line)
            host.append((instance.index, process_time()-start))
            return value

        with patch.object(LocalRun, "step", timed), patch.object(LocalRun, "write", account), \
                patch.object(drift, "splits", measure_splits), patch.object(checks, "choose", choose):
            result = checks.replay(data, root/"B", "B", 390)
        assert len(elapsed) == 10 and len(host) >= 1
        if reference and result != reference:
            raise ValueError("actions, acceptance, checkpoints or prediction digests changed")
        net = list(elapsed)
        for index, cost in host:
            net[index-1] -= cost
        return dict(archive=checksum, trace=sha256(json.dumps(result, sort_keys=True,
                    allow_nan=False).encode()).hexdigest(), predictions=result["predictions"],
                    adopted=[r["round"] for r in result["rounds"] if r["model_adopted"]],
                    first_read=split_times[0], subsequent_reads=sum(split_times[1:]),
                    steps=sum(r["completed_trial_steps"] for r in result["rounds"]),
                    participant=sum(net), first=net[0], after_first=sum(net[1:]),
                    host_validation=sum(elapsed)-sum(net), sdk_total=sum(elapsed))


def benchmark(args):
    runs = {v: [] for v in args.versions}
    for index in range(args.repeats):
        for key in args.versions if index % 2 == 0 else args.versions[::-1]:
            cmd = [sys.executable, "-B", __file__, str(args.data), "--worker", key]
            if args.recorded:
                cmd.extend(["--reference", str(args.recorded[args.versions.index(key)])])
            if args.micro:
                cmd.append("--micro")
            runs[key].append(json.loads(subprocess.check_output(cmd)))
            print(key, index+1, runs[key][-1].get("participant",runs[key][-1].get("train")), file=sys.stderr, flush=True)
    if args.recorded:
        for observations in runs.values():
            assert len({r["trace"] for r in observations}) == 1
        # One sampler can try an extra rejected candidate. The deployed results must match.
        assert len({(tuple(r["predictions"]), tuple(r["adopted"])) for v in runs.values() for r in v}) == 1
    else:
        assert len({run["trace"] for observations in runs.values() for run in observations}) == 1
    keys = ("first_read", "subsequent_reads", "participant", "first", "after_first",
            "host_validation", "sdk_total")
    if args.micro:
        keys = ("train", "validation", "train_append", "validation_append", "single")
    stats = {v: {k: median(x[k] for x in samples) for k in keys} for v, samples in runs.items()}
    return dict(medians=stats, runs=runs)


if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    versions = ("lora_ver29", "lora_ver30")
    cli.add_argument("--versions", nargs=2, default=versions, choices=versions)
    cli.add_argument("--worker", choices=versions, help=argparse.SUPPRESS)
    cli.add_argument("--recorded", nargs=2, type=Path, metavar=("LEFT", "RIGHT"),
                     help="Replay the two private A/B sampler traces, checking every request and output")
    cli.add_argument("--reference", type=Path, help=argparse.SUPPRESS)
    cli.add_argument("--micro", action="store_true", help="whole training and validation feature checks")
    cli.add_argument("--repeats", type=int, default=3)
    args = cli.parse_args()
    if args.repeats < 1:
        cli.error("at least one repetition required")
    if args.recorded and (args.micro or args.worker or len(set(args.versions)) != 2):
        cli.error("recorded replay needs two distinct versions without --micro or --worker")
    result = worker(args.data, args.worker, args.micro, args.reference) if args.worker else benchmark(args)
    print(json.dumps(result, indent=2, allow_nan=False))
