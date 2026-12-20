"""Time B on verified ZIPs. Separate host validation, participant work and SDK predictions."""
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
    raw_features = sha256()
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
        raw_features.update(rows["x"].tobytes())
        raw_features.update(rows["y"].tobytes())
        raw_features.update(json.dumps(rows["ids"]).encode())
        if split == "validation":
            start = process_time()
            independent = read_dataset(path, "regression", [], list(ims._SCHEMA), extend=True)
            result["validation_full"] = process_time()-start
            assert not independent["cache_hits"]
            for key in ("ids", "paths", "sha256"):
                assert independent[key] == rows[key]
            for key in ("x", "y"):
                np.testing.assert_array_equal(independent[key], rows[key])
            del independent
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
        projected = drift.project(model, x)
        old = dict(zip(opts["keys"][:-count], projected, strict=True))
        opts = dict(model=model, lookup=old, digest=digest, width=projected.shape[1])
        start = process_time()
        appended = read_dataset(path, "regression", [], ims._SCHEMA, extend=True, projection=opts)
        result[split+"_append"] = process_time()-start
        assert appended["cache_hits"] == len(old)
        assert appended["sha256"] == rows["sha256"] and appended["ids"] == rows["ids"]
        np.testing.assert_allclose(appended["x"], drift.project(model, rows["x"]), atol=1e-8, rtol=1e-10)
        signature.update(appended["x"].tobytes())
        if split == "validation":
            inputs = [json.loads(b)["inputs"] for b in blocks]
            start = process_time()
            outcomes = np.asarray([predict(model, x)["outputs"]["value"] for x in inputs])
            result["single"] = process_time()-start
            signature.update(outcomes.tobytes())
            np.testing.assert_allclose(outcomes, model.predict(rows["x"]), atol=1e-8, rtol=1e-10)
    return dict(result, trace=signature.hexdigest(), raw_features=raw_features.hexdigest())


def load_trace(path, checksum):
    """Only accept the private run matching the exact ZIP, including prompts and raw replies."""
    summary = json.loads(path.with_name("summary.json").read_bytes())
    if summary["archive"] != checksum:
        raise ValueError("private A/B trace belongs to a different ZIP")
    trace = json.loads(path.read_bytes())["B"]
    rounds = trace["rounds"]
    if (trace["samples"] != 390 or len(trace["predictions"]) != 5 or len(rounds) != 10
            or any(r["round"] != i or r["dataset"] != "B" or len(r["calls"]) != 1
                   for i, r in enumerate(rounds, 1))):
        raise ValueError("incomplete B replay")
    calls = [json.loads(line) for line in path.with_name("calls.jsonl").read_bytes().splitlines()]
    if len(calls) != 20:
        raise ValueError("expected 10 A replies and 10 B replies")
    for r, call in zip(rounds, calls[10:], strict=True):
        if r["request"]["messages"] != call["messages"] or r["calls"][0]["raw"] != call["raw"]:
            raise ValueError("saved B request or response does not match sampler trace")
    return trace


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
        reference = load_trace(recorded, checksum) if recorded else None
        calls = iter(reference["rounds"]) if reference else None

        def from_record(frame):
            saved = next(calls)
            if frame != saved["request"]:
                raise ValueError("B input changed before replay of recorded sampler output")
            return saved["calls"][0]["raw"]

        original_choose = checks.choose
        def scripted(frame):
            if version != "lora_ver31":
                return original_choose(frame)
            options = json.loads(frame["messages"][-1]["content"])["choices"]
            return next(k for k in ("forward", "track", "memory", "pace", "hold") if k in options)

        choose = from_record if reference else scripted
        elapsed, host, split_times = [], [], []
        scoring, states, candidates = [], [], []
        step = LocalRun.step
        send = LocalRun.write
        import contest_harness.predict as prediction
        serve = prediction.serve_predictions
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
            states.append(sum(p.stat().st_size for p in instance.state.rglob("*") if p.is_file()))
            for c in instance.candidates:
                folder, files = instance.uploads[c["upload_id"]]
                candidates.append(sum((folder / item["path"]).stat().st_size for item in files))
            return result

        def score(*args, **kwargs):
            start = process_time()
            result = serve(*args, **kwargs)
            scoring.append(process_time()-start)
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
                patch.object(prediction, "serve_predictions", score), \
                patch.object(drift, "splits", measure_splits), patch.object(checks, "choose", choose):
            result = checks.replay(data, root/"B", "B", 390)
        assert len(elapsed) == 10 and len(host) >= 1 and len(scoring) == 5
        if reference and result != reference:
            raise ValueError("actions, acceptance, checkpoints or prediction digests changed")
        net = list(elapsed)
        for index, cost in host:
            net[index-1] -= cost
        # A new algorithm may choose different actions. Pair identical inputs first,
        # then require deterministic checkpoints and predictions within each ZIP.
        pairing = [result["rounds"][0]["parent_sha256"], result["samples"],
                   [(r["train_sha256"], r["validation_sha256"]) for r in result["rounds"]]]
        return dict(archive=checksum, trace=sha256(json.dumps(result, sort_keys=True,
                    allow_nan=False).encode()).hexdigest(), predictions=result["predictions"],
                    pairing=sha256(json.dumps(pairing).encode()).hexdigest(),
                    recorded=bool(reference), submissions=len(host),
                    state_bytes=sum(states), checkpoint_bytes=sum(candidates),
                    sdk_predictions=sum(scoring), sdk_with_predictions=sum(elapsed)+sum(scoring),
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
    if "lora_ver31" in runs:
        for observations in runs.values():
            if len({r["trace"] for r in observations}) != 1:
                raise ValueError("non-reproducible B replay")
        paired = "raw_features" if args.micro else "pairing"
        if len({r[paired] for v in runs.values() for r in v}) != 1:
            raise ValueError("initial checkpoint, released source splits or raw B features differ")
    elif args.recorded:
        for observations in runs.values():
            assert len({r["trace"] for r in observations}) == 1
        # One sampler can try an extra rejected candidate. The deployed results must match.
        assert len({(tuple(r["predictions"]), tuple(r["adopted"])) for v in runs.values() for r in v}) == 1
    else:
        assert len({run["trace"] for observations in runs.values() for run in observations}) == 1
    keys = ("first_read", "subsequent_reads", "participant", "first", "after_first",
            "host_validation", "sdk_total", "sdk_predictions", "sdk_with_predictions",
            "state_bytes", "checkpoint_bytes", "submissions")
    if args.micro:
        keys = ("train", "validation", "train_append", "validation_append", "validation_full", "single")
    stats = {v: {k: median(x[k] for x in samples) for k in keys} for v, samples in runs.items()}
    return dict(medians=stats, runs=runs)


if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    versions = ("lora_ver29", "lora_ver30", "lora_ver31")
    cli.add_argument("--versions", nargs=2, default=versions[:2], choices=versions)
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
