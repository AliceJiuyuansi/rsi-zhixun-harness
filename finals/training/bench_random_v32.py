"""Six fixed C schedules, paired A6/joint and A1/carry, no model service.

Build both release ZIPs first. Use the official v4 data root and an unused
output directory. Each worker loads a single package in a new interpreter.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import replay_transfer as host
from replay_c_v23 import choose, read

FIRST = (32117, 32147, 32189)
SECOND = (741803, 1269971, 5689223)
BASELINE, CHALLENGER = "v31", "v32"
ACTIONS = {BASELINE: "A6", CHALLENGER: "A1"}


def digest(raw):
    return sha256(raw).hexdigest()


def write(path, value):
    with path.open("x") as f:
        json.dump(value, f, allow_nan=False, indent=2)


def schedule(data):
    raw = (data/"C/public/train.jsonl").read_bytes()
    lines = raw.splitlines(keepends=True)
    y = np.array([json.loads(line)["answer"] for line in lines])
    engines = np.split(np.arange(len(y)), np.flatnonzero(np.diff(y) > 0)+1)
    if len(engines) != 4 or min(map(len, engines)) < 25:
        raise ValueError("expected four complete sources")
    jobs = []
    for device, g in enumerate(engines):
        source = digest(b"".join(lines[j] for k, group in enumerate(engines) if k != device
                                 for j in group))
        for seed in FIRST+SECOND:
            rng = np.random.default_rng(np.random.SeedSequence([seed, device]))
            order = np.sort(rng.choice(len(g), 25, replace=False))
            scored = digest(b"".join(lines[i] for i in g[order]))
            jobs.append(dict(device=device, seed=seed, size=len(g), indices=order.tolist(),
                             train=source, scored=scored))
    return dict(source=digest(raw), jobs=jobs, numpy=np.__version__,
                packages={v: digest((host.ROOT/"dist"/f"lora_ver{v[1:]}.zip").read_bytes())
                          for v in ACTIONS})


class RandomWindow:
    """Override only the host's offline linspace call. Check the resulting row hash."""
    def __init__(self, job):
        self.job = job
        self.used = False

    def linspace(self, start, end, count):
        if self.used or (start, end, count) != (0, self.job["size"]-1, 25):
            raise ValueError("offline sampling protocol changed")
        self.used = True
        return np.asarray(self.job["indices"], dtype=float)

    def __getattr__(self, key):
        return getattr(np, key)


def folder(root, job, version):
    return root / f"s{job['seed']}-d{job['device']}-{version}"


def worker(args):
    index, version = args.worker
    job = json.loads((args.output/"manifest.json").read_text())["jobs"][int(index)]
    window = RandomWindow(job)
    # The submitted code imports its own unmodified NumPy and never sees a
    # device index, selection seed, label, or other hidden query.
    with TemporaryDirectory(dir=args.output) as tmp, patch.object(host, "np", window):
        host.replay(args.data, version, folder(args.output, job, version), Path(tmp),
                    callback=lambda frame: choose(frame, ACTIONS[version]),
                    sparse=True, held_device=job["device"], online_v31=True)
    if not window.used:
        raise ValueError("offline schedule was ignored")


def paired(root, manifest, job):
    result = dict(device=job["device"], seed=job["seed"])
    setup = None
    for version, initial in ACTIONS.items():
        path = folder(root, job, version)
        if (path/"zip.sha256").read_text().strip() != manifest["packages"][version]:
            raise ValueError("package changed")
        fold, = read(path, "fold")
        if (fold["train"], fold["scored"]) != (job["train"], job["scored"]):
            raise ValueError("wrong training split or query schedule")
        rounds, scores = read(path, "rounds"), read(path, "scores")
        last, = read(path, "last")
        online = read(path, "online")
        if (len(rounds) != 10 or [s["stage"] for s in scores] != [1, 2, 3, 4, 5]
                or [r["n"] for r in online] != [5]*5+[25]):
            raise ValueError("incomplete SDK replay")
        pair = (rounds[0]["parent_sha256"],
                [(r["train_sha256"], r["validation_sha256"]) for r in rounds])
        if setup is None:
            setup = pair
        if setup != pair:
            raise ValueError("unpaired starting model or release")
        update = "A7" if version == "v31" else "A1"
        for record in rounds:
            want = initial if record["signal"] == "init" else update
            if (not record["state_saved"] or record["fallback_reason"]
                    or record["choice"] != (want if want in record["allowed"] else "A8")):
                raise ValueError("action or SDK contract failure")
        stages = [s["rmse"] for s in scores]
        rmses = [np.sqrt(np.mean(np.square(r["error"]))) for r in online]
        np.testing.assert_allclose(rmses, [*stages, last["rmse"]], atol=1.e-9, rtol=0.)
        result[version] = dict(stages=stages, final=last["rmse"],
                               actions=[r["choice"] for r in rounds],
                               outcomes=[r["outcome"] for r in rounds],
                               rmse=float(np.sqrt(np.mean(np.square(stages)))),
                               max_delta=max(r["max_abs_delta"] for r in [*scores, last]))
    return result


def summary(pairs):
    result = dict(count=len(pairs))
    for v in ACTIONS:
        errors = np.array([r[v]["stages"] for r in pairs])
        stages = np.sqrt((errors**2).mean(axis=0))
        result[v] = dict(stages=stages.tolist(), worst_stage=float(stages.max()),
                         worst_window=float(errors.max()), rmse=float(np.sqrt((errors**2).mean())),
                         final=float(np.sqrt(np.mean([r[v]["final"]**2 for r in pairs]))))
    result["improved"] = sum(r[CHALLENGER]["rmse"] < r[BASELINE]["rmse"]-1.e-7 for r in pairs)
    result["worsened"] = sum(r[CHALLENGER]["rmse"] > r[BASELINE]["rmse"]+1.e-7 for r in pairs)
    return result


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = schedule(args.data)
    write(args.output/"manifest.json", manifest)

    def launch(job):
        index, version = job
        cmd = [sys.executable, "-B", __file__, args.data, args.output,
               "--baseline", BASELINE, "--challenger", CHALLENGER, "--worker", str(index), version]
        path = folder(args.output, manifest["jobs"][index], version).with_suffix(".log")
        with path.open("x") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(launch, [(i, v) for i in range(len(manifest["jobs"])) for v in ACTIONS]))
    pairs = [paired(args.output, manifest, job) for job in manifest["jobs"]]
    report = {}
    for label, seeds in (("first", FIRST), ("second", SECOND), ("all", FIRST+SECOND)):
        group = [r for r in pairs if r["seed"] in seeds]
        report[label] = dict(aggregate=summary(group),
                             devices=[summary([r for r in group if r["device"] == i])
                                      for i in range(4)],
                             seeds={s: summary([r for r in group if r["seed"] == s]) for s in seeds})
    write(args.output/"paired.json", dict(groups=report, windows=pairs))
    print(json.dumps(report["all"]["aggregate"], indent=2))


if __name__ == "__main__":
    os.umask(0o077)
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    parser.add_argument("--baseline", choices=("v31", "v32"), default="v31")
    parser.add_argument("--challenger", choices=("v32", "v33"), default="v32")
    args = parser.parse_args()
    BASELINE, CHALLENGER = args.baseline, args.challenger
    if BASELINE == CHALLENGER:
        parser.error("baseline and challenger must differ")
    if BASELINE == "v32":
        os.environ["RSI_REPLAY_V32_C_ONLINE"] = "1"
    ACTIONS = {BASELINE: "A6" if BASELINE == "v31" else "A1", CHALLENGER: "A1"}
    worker(args) if args.worker else run(args)
