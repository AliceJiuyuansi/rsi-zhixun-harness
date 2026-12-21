"""One ten-round SDK replay on a held C target. Costs ten PyTRiO calls."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess
import sys

import bench_random_v34 as suite


def main(a):
    schedule = json.loads((a.replay/"manifest.json").read_bytes())
    if a.job is None:
        seed = schedule["jobs"][0]["seed"]
        job, = [j for j in schedule["jobs"] if j["device"] == 3 and j["seed"] == seed]
    else:
        job = schedule["jobs"][a.job]
        seed = job["seed"]
    stamp = suite.archive(a.version)
    uri = suite.sampler(a.weights)
    if json.loads((a.weights.parent/"config.json").read_bytes())["archive"] != stamp:
        raise ValueError("weights trained on a different release")
    version = "v"+a.version
    actions = tuple(schedule["actions"])
    if schedule["packages"][version] != stamp:
        raise ValueError("replay and ZIP mismatch")
    if a.execute:
        a.output.mkdir(parents=True, exist_ok=False)
        schedule.pop("actions", None)
        schedule.update(policy="live", jobs=[job])
        suite.bench.write(a.output/"manifest.json", schedule)
        cmd = [sys.executable, "-B", Path(suite.__file__), a.data, a.output,
               "--reference", a.replay, "--candidate", version, "--worker", "0",
               "--weights", a.weights, "--python", a.python, "--tokenizer", a.tokenizer,
               "--execute"]
        subprocess.run(cmd, check=True, stdout=sys.stderr)
    pair, report, _ = suite.inspect(a.output, job, version, stamp, None, uri)
    expected = suite.inspect(a.replay, job, version, stamp, actions)[0]
    if pair != expected:
        raise ValueError("source, release order or parent mismatch")
    print(json.dumps(dict(seed=seed, device=job["device"], archive=stamp, **report), indent=2))


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("data", "replay", "weights", "python", "tokenizer", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--job", type=int, help="alternate zero-based job index")
    parser.add_argument("--version", choices=("37", "38", "39", "40"), default="37")
    parser.add_argument("--execute", action="store_true", help="without this flag only audit a saved replay")
    main(parser.parse_args())
