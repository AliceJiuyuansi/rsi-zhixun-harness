"""Opt-in live C replays on three contiguous schedules, one ZIP process per held device."""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from audit_folds_v22 import audit
from replay_transfer import ROOT
from report_v17 import digest, lines, load
from trio_audit_v31 import check_calls, paired

CASES = ("early", "middle", "late")


def expected(data):
    raw = (data/"C/public/train.jsonl").read_bytes().splitlines(keepends=True)
    y = np.asarray([json.loads(row)["answer"] for row in raw])
    units = np.split(np.arange(len(y)), np.flatnonzero(np.diff(y) > 0)+1)
    if len(units) != 4 or min(map(len, units)) < 25:
        raise ValueError("expected four full training trajectories")
    fixtures = {}
    for i, unit in enumerate(units):
        train = b"".join(raw[j] for k, group in enumerate(units) if k != i for j in group)
        for case, start in zip(CASES, (0, (len(unit)-25)//2, len(unit)-25), strict=True):
            test = b"".join(raw[j] for j in unit[start:start+25])
            fixtures[case, i] = dict(held_device=i, train=sha256(train).hexdigest(),
                                     scored=sha256(test).hexdigest())
    return fixtures


def control(prefix, case, i, split):
    path = Path(str(prefix)+case)/f"v31-{i}"
    if ((path/"zip.sha256").read_text().strip() != digest(ROOT/"dist/lora_ver31.zip")
            or lines(path/"fold.jsonl") != [split]):
        raise ValueError("control package or fold mismatch")
    rounds = lines(path/"rounds.jsonl")
    if ([r["choice"] for r in rounds] != ["A6", "A8"]+["A7", "A8"]*4
            or any(r["policy"] != "lora_ver31" or r["fallback_reason"] for r in rounds)):
        raise ValueError("expected scripted dynamic and joint control")
    return path


def report(case, output, weights, fixtures, controls):
    folder = output/case
    summary = audit(folder, weights, versions=(32,))["lora_ver32"]
    uri = load(weights)["uri"]
    trials, ref, ref_final = [], [], []
    choices, adopted = Counter(), Counter()
    for i in range(4):
        path = folder/f"v32-{i}"
        sdk = path/"sdk"
        if lines(sdk/"fold.jsonl") != [fixtures[case, i]]:
            raise ValueError("different training fold or replay schedule")
        rounds = lines(sdk/"rounds.jsonl")
        check_calls(lines(path/"calls.jsonl"), rounds, uri)
        trials.append(lines(sdk/"scores.jsonl"))
        summary["folds"][i]["choices"] = [r["choice"] for r in rounds]
        for r in rounds:
            key = r["signal"]+"-"+r["choice"]
            choices[key] += 1
            adopted[key] += int(r["model_adopted"])
        if controls:
            legacy = controls[case, i]
            paired(lines(legacy/"rounds.jsonl"), rounds)
            ref.append([r["rmse"] for r in lines(legacy/"scores.jsonl")])
            ref_final.append(lines(legacy/"last.jsonl")[0]["rmse"])
    def values(key):
        return np.array([[row[key] for row in batch] for batch in trials])
    summary.update(bias=values("bias").mean(0).tolist(),
                   teacher=np.sqrt((values("teacher_rmse")**2).mean(0)).tolist(),
                   prediction_cpu=float(values("prediction_cpu").sum()),
                   max_abs_delta=float(values("max_abs_delta").max()),
                   choices=choices, adopted=adopted)
    if controls:
        reference = np.asarray(ref)
        delta = values("rmse")-reference
        summary.update(control="scripted ver31 dynamic + joint", baseline=np.sqrt((reference**2).mean(0)).tolist(),
                       baseline_final=float(np.sqrt(np.mean(np.square(ref_final)))),
                       baseline_pooled=float(np.sqrt(np.mean(reference**2))), baseline_worst=float(reference.max()),
                       per_device_delta=delta.tolist(), better=(delta < -1.e-8).sum(0).tolist(),
                       worse=(delta > 1.e-8).sum(0).tolist())
    return summary


def run(args):
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    os.environ.pop("PYTHONPATH", None)
    output = args.log/("stress-"+args.name)
    adapter = args.log/args.name
    weights = adapter/"weights.json"
    archive = digest(ROOT/"dist/lora_ver32.zip")
    if (load(adapter/"config.json")["archive"] != archive
            or f"{archive}  lora_ver32.zip" not in (ROOT/"SHA256SUMS").read_text().splitlines()
            or load(weights)["uri"] != load(args.log/"receipts"/args.name/"record.json")["sampler_uri"]):
        raise ValueError("training ZIP or registered sampler mismatch")
    fixtures = expected(args.data)
    controls = {key: control(args.control, *key, split) for key, split in fixtures.items()} if args.control else {}
    jobs = [(case, i) for case in CASES for i in range(4)
            if not (output/case/f"v32-{i}"/"summary.json").exists()]
    if jobs and not args.execute:
        print(f"{len(jobs)} missing SDK replays. Use --execute for {len(jobs)*10} paid calls.")
        return
    if any((output/case/f"v32-{i}").exists() for case, i in jobs):
        raise FileExistsError("preserve incomplete job separately before an explicit rerun")

    def worker(job):
        case, index = job
        dest = output/case/f"v32-{index}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-B", str(ROOT/"training/brief_sdk_v21.py"),
               args.data, dest, weights, args.tokenizer, args.python, "v32", "--native",
               "--device", str(index), "--schedule", case, "--execute"]
        with dest.with_suffix(".log").open("a") as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
        print(case, index, "ok", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(worker, jobs))
    summaries = {case: report(case, output, weights, fixtures, controls) for case in CASES}
    (output/"summary.json").write_text(json.dumps(summaries, indent=2, allow_nan=False)+"\n")
    for case, row in summaries.items():
        print(case, row["stages"], row["pooled"], row["worst"], row["fallback"])


if __name__ == "__main__":
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for key in ("data", "log", "name", "tokenizer", "python"):
        cli.add_argument(key, type=str if key == "name" else Path)
    cli.add_argument("--control", help="prefix of three scripted ver31 folders, e.g. /path/paired-")
    cli.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    cli.add_argument("--execute", action="store_true", help="up to 120 paid sampler calls")
    run(cli.parse_args())
