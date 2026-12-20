"""Paired host verification for C. Only the scorer or the ZIP changes between arms."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from replay_c_v23 import read
from replay_transfer import replay

ARMS = {"teacher32": "v32", "online32": "v32", "online33": "v33"}
MODES = ("sparse", "early", "middle", "late")


def choose(frame):
    menu = json.loads(frame["messages"][-1]["content"])["choices"]
    return next(name for name in ("lifetime", "carry", "offset", "joint", "hold") if name in menu)


def worker(args):
    arm, mode, device = args.job
    os.environ["RSI_REPLAY_V32_C_ONLINE"] = "1" if arm == "online32" else "0"
    with TemporaryDirectory() as tmp:
        replay(args.data, ARMS[arm], args.output, Path(tmp), callback=choose,
               sparse=True, held_device=int(device), schedule=mode)


def collect(folder):
    r = read(folder, "rounds")
    s = read(folder, "scores")
    final, = read(folder, "last")
    assert len(r) == 10 and [x["n"] for x in s] == [5]*5 and final["n"] == 25
    assert all(x["state_saved"] and not x["fallback_reason"] for x in r)
    for prev, cur in zip(r, r[1:]):
        assert prev["selected_id"] == cur["parent_id"]
    keys = r[0]["parent_sha256"], [(x["train_sha256"], x["validation_sha256"]) for x in r]
    deltas = [abs(x["host_metric"]-x["results"][x["choice"]]["value"])
              for x in r if "host_metric" in x]
    if r[0]["policy"] == "lora_ver33":
        assert deltas == [x["host_abs_delta"] for x in r if "host_metric" in x]
    return keys, dict(outcomes=[x["outcome"] for x in r], stages=[x["rmse"] for x in s],
                      final=final["rmse"], max_delta=max(deltas),
                      host_checks=sum("host_metric" in x for x in r))


def aggregate(rows):
    error = np.array([x["stages"] for x in rows])
    return dict(stages=np.sqrt(np.mean(error**2, axis=0)).tolist(),
                pooled=np.sqrt(np.mean(error**2)), final=np.sqrt(np.mean([x["final"]**2 for x in rows])),
                outcomes=Counter(y for x in rows for y in x["outcomes"]),
                first_update=Counter(x["outcomes"][2] for x in rows),
                host_checks=sum(x["host_checks"] for x in rows),
                max_delta=max(x["max_delta"] for x in rows))


def main(args):
    args.output.mkdir(parents=True, exist_ok=False)

    def run(job):
        arm, mode, device = job
        folder = args.output/f"{arm}-{mode}-{device}"
        with folder.with_suffix(".log").open("x") as f:
            subprocess.run([sys.executable, "-B", __file__, args.data, folder,
                            "--job", arm, mode, str(device)], check=True, stdout=f, stderr=f)
        return job, collect(folder)

    jobs = [(arm, mode, i) for mode in MODES for i in range(4) for arm in ARMS]
    pairs, report = {}, {}
    with ThreadPoolExecutor(args.workers) as pool:
        for (arm, mode, i), (keys, row) in pool.map(run, jobs):
            if keys != pairs.setdefault((mode, i), keys):
                raise ValueError("unpaired starting point or release")
            report.setdefault(arm, {}).setdefault(mode, []).append(row)
    summary = {arm: {**{m: aggregate(g) for m, g in modes.items()},
                     "all": aggregate([r for rows in modes.values() for r in rows])}
               for arm, modes in report.items()}
    for arm in ARMS:
        print(arm, summary[arm]["all"])
    current = summary["online33"]["all"]
    assert current["host_checks"] >= 16 and current["max_delta"] < 1.e-8
    assert not current["outcomes"]["host_veto"]
    assert summary["online32"]["all"]["outcomes"]["host_veto"] > 0
    (args.output/"paired.json").write_text(json.dumps(dict(summary=summary, folds=report),
                                                      indent=2, allow_nan=False))


if __name__ == "__main__":
    os.umask(0o077)
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    cli.add_argument("--job", nargs=3)
    args = cli.parse_args()
    worker(args) if args.job else main(args)
