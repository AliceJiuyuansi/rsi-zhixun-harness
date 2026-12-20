"""Time exact B computations in isolation using the checked ver34 archive.

The fixed action path is forward, then track where a new release is available.
No model service is called. Each run has a new process and SDK workspace.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from unittest.mock import patch
from zipfile import ZipFile

import bench_b_v30 as bench


def interleaved(args):
    """On one fitted spectral anchor, alternate old/new order every 48 rows."""
    from importlib.util import module_from_spec, spec_from_file_location
    from time import process_time

    def compare(data, checksum):
        import ims
        from baselines.data import read_dataset
        from baselines.model import Model
        from evidence import TrainingSplit
        import signals

        path = bench.checks.ROOT/"src/ims.py"
        spec = spec_from_file_location("trial_ims", path)
        trial = module_from_spec(spec)
        spec.loader.exec_module(trial)
        variants = ims.predict, trial.predict
        folder = data/"B/public"
        rows = read_dataset(folder/"train.jsonl", "regression", [], ims._SCHEMA, extend=True)
        x, y = rows["x"][:-390], rows["y"][:-390]
        base = Model("regression", ims._SCHEMA, [], x[:, :8], y)
        base.meta["profile"] = "B"
        model = signals.fit(base, TrainingSplit(x=x, y=y, sha256="subset"), signals.PLANS["B"]["A2"])
        result = dict(base_archive=checksum, single_sha256=sha256(path.read_bytes()).hexdigest())
        for split in ("train", "validation"):
            lines = (folder/(split+".jsonl")).read_bytes().splitlines()
            inputs = [json.loads(v)["inputs"] for v in (lines[-390:] if split == "train" else lines)]
            readings = []
            for repeat in range(args.repeats):
                elapsed = [0., 0.]
                for start in range(0, len(inputs), 48):
                    block = inputs[start:start+48]
                    predictions = []
                    for i in ((0, 1) if (repeat+start//48) % 2 == 0 else (1, 0)):
                        predict = variants[i]
                        t0 = process_time()
                        values = [predict(model, row) for row in block]
                        elapsed[i] += process_time()-t0
                        predictions.append(values)
                    if predictions[0] != predictions[1]:
                        raise ValueError("changed B single-sample prediction")
                readings.append(elapsed)
            result["forward" if split == "train" else split] = dict(
                samples=len(inputs), runs=readings, medians=[median(v) for v in zip(*readings)])
        return result

    with patch.object(bench, "components", compare):
        return bench.worker(args.data, "lora_ver34", True)


def measure(data, arm, micro):
    files = ("src/ims.py",)
    changes = {k: (bench.checks.ROOT/k).read_bytes() for k in files} if arm == "v35" else {}

    class Trial(ZipFile):
        def extractall(self, path):
            super().extractall(path)
            for name, new in changes.items():
                (path/name).write_bytes(new)

    with patch.object(bench, "ZipFile", Trial):
        result = bench.worker(data, "lora_ver34", micro)
    result["base_archive"] = result.pop("archive")
    result["substitutions"] = {k: sha256(v).hexdigest() for k, v in changes.items()}
    return result


def paired(args):
    runs = {"v34": [], "v35": []}
    for i in range(args.repeats):
        for arm in (reversed(runs) if i % 2 else runs):
            cmd = [sys.executable, "-B", __file__, str(args.data), "--arm", arm]
            if args.micro:
                cmd.append("--micro")
            row = json.loads(subprocess.check_output(cmd))
            runs[arm].append(row)
            print(arm, i+1, row.get("sdk_with_predictions", row.get("single")),
                  file=sys.stderr, flush=True)
    for key in ("base_archive", "trace", "raw_features" if args.micro else "pairing"):
        if len({r[key] for rows in runs.values() for r in rows}) != 1:
            raise ValueError(f"unpaired B results in {key}")
    names = (("train", "train_append", "validation", "validation_append", "validation_full", "single")
             if args.micro else ("first_read", "subsequent_reads", "participant", "host_validation",
                                 "sdk_predictions", "sdk_with_predictions"))
    stats = {arm: {k: median(row[k] for row in rows) for k in names} for arm, rows in runs.items()}
    return {"medians": stats, "runs": runs}


if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--arm", choices=("v34", "v35"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--micro", action="store_true")
    mode.add_argument("--interleaved", action="store_true", help="alternate 48-row blocks in one process")
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("positive repeat count required")
    if args.interleaved:
        output = interleaved(args)
    else:
        output = measure(args.data, args.arm, args.micro) if args.arm else paired(args)
    print(json.dumps(output, indent=2, allow_nan=False))
