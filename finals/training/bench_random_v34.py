"""Paired C replay. Six earlier training schedules and three additional seeds.

--make-baseline builds a fixed ver33 lifetime/carry reference once.
--reference points to those completed trajectories. Default ver34 actions
are scripted. --execute opts into ten paid sampler queries per trajectory.
The three new schedules reuse the same four engines and are not new devices.
"""
from argparse import ArgumentParser, SUPPRESS
from concurrent.futures import ThreadPoolExecutor
from state_check_v36 import state_ok
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import bench_random_v32 as bench
from eval_live_v34 import archive, check, sampler, trajectory, validate_calls
from evaluate_v15 import service
import replay_transfer as host


OLD = bench.FIRST+bench.SECOND
NEW = (5100347, 7200593, 9300679)
SEEDS = dict(old=OLD, new=NEW, all=OLD+NEW)


def schedule(args):
    # Reuse the exact previous split generator and random number semantics.
    versions = {"v33": None}
    if not args.make_baseline:
        versions[args.candidate] = None
    with patch.multiple(bench, FIRST=OLD, SECOND=NEW, ACTIONS=versions):
        manifest = bench.schedule(args.data)
    for version in versions:
        check(manifest["packages"][version] == archive(version[1:]), "package mismatch")
    check(len({j["scored"] for j in manifest["jobs"]}) == 36, "duplicate schedules")
    manifest["jobs"] = [j for j in manifest["jobs"] if j["seed"] in SEEDS[args.group]]
    manifest["policy"] = "live" if args.execute else "fixed"
    if not args.execute:
        manifest["actions"] = [args.initial, args.update]
    return manifest


def fixed(obs, initial, update):
    want = initial if obs.get("signal") == "init" else update
    if want in ("atlas", "phase", "dynamic") and want not in obs["choices"]:
        want = "rate-balance"
    if want in ("rate", "rate-balance"):
        later = "balance" if want == "rate-balance" else "local"
        want = "rate" if "rate" in obs["choices"] else later
    if want in ("arrival", "arrival-balance"):
        later = "balance" if want == "arrival-balance" else "local"
        want = "arrival" if "arrival" in obs["choices"] else later
    return want if want in obs["choices"] else "hold"


def worker(args):
    version = "v33" if args.make_baseline else args.candidate
    args.version = version
    args.policy = "live" if args.execute else "fixed"
    listing = json.loads((args.output/"manifest.json").read_text())
    job = listing["jobs"][args.worker]
    window = bench.RandomWindow(job)
    root = bench.folder(args.output, job, version)
    uri = sampler(args.weights) if args.execute else None
    with service(args) as proc, TemporaryDirectory(dir=args.output) as tmp, patch.object(host, "np", window):
        def choose(frame):
            messages = frame["messages"]
            if not args.execute:
                return fixed(json.loads(messages[-1]["content"]), args.initial, args.update)
            print(json.dumps([messages]), file=proc.stdin, flush=True)
            reply = json.loads(proc.stdout.readline())
            check(reply["messages"] == messages and reply["model"] == uri, "wrong sampler response")
            host.append(root/"calls.jsonl", reply)
            return reply["raw"]

        host.replay(args.data, version, root, Path(tmp), callback=choose,
                    sparse=True, held_device=job["device"])
    check(window.used, "random release schedule ignored")


def inspect(root, job, version, stamp, actions, uri=None):
    folder = bench.folder(root, job, version)
    check((folder/"zip.sha256").read_text().strip() == stamp, "wrong ZIP")
    pair, rounds, scores, last, online = trajectory(folder)
    fold, parent, _ = pair
    check(fold == dict(held_device=job["device"], train=job["train"], scored=job["scored"]),
          "unexpected held-out trajectory")
    run = None
    tokens = 0
    if uri:
        calls = bench.read(folder, "calls")
        run = validate_calls(calls, rounds, uri)
        tokens = sum(c["input"]+c["output"] for c in calls)
    peak = 0.
    for i, row in enumerate(rounds):
        call, = row["calls"]
        choice = row["choice"]
        check(row["policy"] == "lora_ver"+version[1:] and row["round"] == i+1
              and state_ok(row) and choice in row["allowed"] and len(row["results"]) <= 1
              and row["parent_sha256"] == parent and row["outcome"] != "host_veto"
              and (not i or row["parent_id"] == rounds[i-1]["selected_id"]),
              "broken candidate or checkpoint chain")
        if not uri:
            want = fixed(call["observation"], *actions)
            check(not row["fallback_reason"] and choice == call["mapping"][want], "wrong fixed choice")
        result = row["results"].get(choice, {})
        if row.get("host_metric") is not None:
            delta = abs(row["host_metric"]-result["value"])
            check(delta == row["host_abs_delta"] and np.isfinite(delta), "incorrect verification")
            peak = max(peak, delta)
        check(row["model_adopted"] == (row["selected_id"] != row["parent_id"]), "invalid adoption")
        if row["model_adopted"]:
            check(not row["fallback_reason"] and row["selected_id"] == row["candidate_id"],
                  "invalid selected checkpoint")
            parent = result["sha256"]
        if i % 2:
            check("sha256:"+online[i//2]["checkpoint"] == parent, "stage used different checkpoint")
    check("sha256:"+online[-1]["checkpoint"] == parent, "wrong final checkpoint")
    stages = [s["rmse"] for s in scores]
    report = dict(stages=stages, rmse=float(np.sqrt(np.mean(np.square(stages)))),
                  final=last["rmse"], bias=[r["bias"] for r in scores],
                  actions=[r["choice"] for r in rounds], outcomes=[r["outcome"] for r in rounds],
                  adopted=[r["round"] for r in rounds if r["model_adopted"]],
                  max_host_delta=peak, tokens=tokens, fallback=sum(bool(r["fallback_reason"]) for r in rounds))
    return pair, report, run


def summary(rows, versions):
    result = dict(count=len(rows))
    for v in versions:
        group = [r[v] for r in rows]
        e = np.array([r["stages"] for r in group])
        stages = np.sqrt((e**2).mean(0))
        result[v] = dict(stages=stages.tolist(), rmse=float(np.sqrt((e**2).mean())),
                         worst_stage=float(stages.max()), worst_window=float(e.max()),
                         final=float(np.sqrt(np.mean([r["final"]**2 for r in group]))),
                         bias=np.mean([r["bias"] for r in group], axis=0).tolist(),
                         max_host_delta=max(r["max_host_delta"] for r in group),
                         fallback=sum(r["fallback"] for r in group),
                         tokens=sum(r["tokens"] for r in group))
    if len(versions) == 2:
        candidate = next(v for v in versions if v != "v33")
        change = np.array([[r[candidate]["rmse"]-r["v33"]["rmse"],
                            *np.subtract(r[candidate]["stages"], r["v33"]["stages"])] for r in rows])
        result["improved"] = (change < -1.e-7).sum(0).tolist()
        result["worsened"] = (change > 1.e-7).sum(0).tolist()
    return result


def run(args):
    manifest = schedule(args)
    jobs, packages = manifest["jobs"], manifest["packages"]
    uri = sampler(args.weights) if args.execute else None
    references = {}
    if args.reference:
        for i, j in enumerate(jobs):
            references[i] = inspect(args.reference, j, "v33", packages["v33"], ("lifetime", "carry"))
    args.output.mkdir(parents=True, exist_ok=False)
    bench.write(args.output/"manifest.json", manifest)
    version = "v33" if args.make_baseline else args.candidate

    def launch(i):
        cmd = [sys.executable, "-B", __file__, *sys.argv[1:], "--worker", str(i)]
        log = bench.folder(args.output, jobs[i], version).with_suffix(".log")
        with log.open("x") as stream:
            subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(launch, range(len(jobs))))
    rows, sessions = [], set()
    for i, j in enumerate(jobs):
        pair, report, session = inspect(args.output, j, version, packages[version],
                                        (args.initial, args.update), uri)
        row = dict(device=j["device"], seed=j["seed"])
        if args.reference:
            ref_pair, row["v33"], _ = references[i]
            check(ref_pair == pair, "unpaired parent or release hashes")
        if session:
            check(session not in sessions, "reused sampling session")
            sessions.add(session)
        row[version] = report
        rows.append(row)
    groups = {}
    for label, seeds in SEEDS.items():
        subset = [r for r in rows if r["seed"] in seeds]
        if subset and len(subset) == 4*len(seeds):
            groups[label] = dict(aggregate=summary(subset, packages),
                                 devices=[summary([r for r in subset if r["device"] == i], packages)
                                          for i in range(4)],
                                 seeds={s: summary([r for r in subset if r["seed"] == s], packages)
                                        for s in seeds})
    bench.write(args.output/"paired.json", dict(groups=groups, windows=rows,
                                                 comparison_order=["pooled", "S1", "S2", "S3", "S4", "S5"]))
    print(json.dumps(groups[args.group]["aggregate"], indent=2, allow_nan=False))


if __name__ == "__main__":
    os.umask(0o077)
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--make-baseline", action="store_true")
    source.add_argument("--reference", type=Path)
    cli.add_argument("--candidate", choices=("v34", "v35", "v36", "v37", "v38", "v39", "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "v48", "v49", "v50", "v51", "v52"), default="v34")
    cli.add_argument("--initial", choices=("clock", "flight", "scale", "health", "curve", "robust", "lifetime"), default="curve")
    cli.add_argument("--update", choices=("atlas", "phase", "dynamic", "rate", "rate-balance", "arrival", "arrival-balance", "carry", "local", "balance", "pace"), default="carry")
    cli.add_argument("--group", choices=SEEDS, default="all")
    cli.add_argument("--workers", type=int, choices=range(1, 9), default=1)
    cli.add_argument("--worker", type=int, help=SUPPRESS)
    cli.add_argument("--execute", action="store_true", help="paid PyTRiO calls for candidate only")
    for name in ("weights", "tokenizer", "python"):
        cli.add_argument("--"+name, type=Path)
    cli.add_argument("--fresh", action="store_true",
                     help="v39 validation: replace the three new seeds, keep legacy defaults unchanged")
    args = cli.parse_args()
    if args.fresh:
        if args.group != "new":
            cli.error("use --fresh with --group new")
        NEW = (3910001, 3910037, 3910081)
        SEEDS.update(new=NEW, all=OLD+NEW)
    if args.make_baseline:
        args.initial, args.update = "lifetime", "carry"
    if args.execute and (args.make_baseline or not all((args.weights, args.tokenizer, args.python))):
        cli.error("--execute requires --reference, --weights, --tokenizer and --python")
    if args.worker is None:
        run(args)
    else:
        worker(args)
