"""Isolate the B reader change from all policy, sampler and C changes.

Run from finals after building the published ver31 ZIP. Both arms use that
same checked archive. In the second arm replace only the reader in the
temporary extraction, never the ZIP or any published checksum.
"""
import argparse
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


def run(data, reader, micro):
    source = "src/ims_v30.py"
    replacement = (bench.checks.ROOT/source).read_bytes()

    class TrialZip(ZipFile):
        def extractall(self, path):
            super().extractall(path)
            if reader == "v32":
                (path/source).write_bytes(replacement)

    with patch.object(bench, "ZipFile", TrialZip):
        result = bench.worker(data, "lora_ver31", micro)
    result["base_archive"] = result.pop("archive")
    if reader == "v32":
        result["replacement_sha256"] = sha256(replacement).hexdigest()
    return result


def compare(args):
    samples = {"v31": [], "v32": []}
    for pair in range(args.repeats):
        for reader in reversed(samples) if pair % 2 else samples:
            cmd = [sys.executable, "-B", __file__, str(args.data), "--reader", reader]
            if args.micro:
                cmd.append("--micro")
            sample = json.loads(subprocess.check_output(cmd))
            samples[reader].append(sample)
            print(reader, pair+1, file=sys.stderr, flush=True)
    for field in ("base_archive", "trace", "raw_features" if args.micro else "pairing"):
        if len({row[field] for group in samples.values() for row in group}) != 1:
            raise ValueError(f"B replay differs in {field}")
    cols = ("train", "validation", "validation_full", "train_append", "validation_append", "single"
            ) if args.micro else ("first_read", "subsequent_reads", "participant",
                                  "host_validation", "sdk_with_predictions")
    stats = {key: {name: median(row[name] for row in group) for name in cols}
             for key, group in samples.items()}
    return dict(medians=stats, runs=samples)


if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--reader", choices=("v31", "v32"), help=argparse.SUPPRESS)
    parser.add_argument("--micro", action="store_true")
    parser.add_argument("--repeats", type=int, default=2)
    options = parser.parse_args()
    if options.repeats < 1:
        parser.error("at least one pair required")
    report = run(options.data, options.reader, options.micro) if options.reader else compare(options)
    print(json.dumps(report, indent=2, allow_nan=False))
