"""Paired SDK probe of C's weak-vote branch on source-gain perturbations.

Three fixtures chosen to exercise the rare condition, not for estimating
accuracy. The perturbed training trajectories live in a temporary folder.
Launch each ZIP in a clean process so imports cannot cross releases.
"""
from argparse import ArgumentParser
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from bench_random_v34 import archive, bench, inspect, sampler

# First active weak-vote example per device in the third raw stress panel.
# Indices are used only by this offline probe to define input fixtures.
CASES = [(1, 11, 461003), (2, 14, 461047), (3, 14, 461057)]


def fixture(data, tmp, device, perturbation, seed):
    from bench_release_v44 import decode_signal, ds, fit_start, read_dataset, shifts
    src = data/"C/public/train.jsonl"
    raw = src.read_bytes().splitlines(keepends=True)
    cfg = json.loads((data/"C/baselines/configs/C.json").read_bytes())
    y = read_dataset(src, "regression", [], extend=True)["y"]
    held = ds.sections(y)[device]
    idx = np.setdiff1d(np.arange(len(raw)), held)
    parent, train = fit_start(tmp, raw, idx, cfg)
    model = ds.fit(parent, train, ds.COLD38["A16"])
    gain = list(shifts(model.meta["signal_v5"], train))[perturbation-1][1]
    for i in held:
        item = json.loads(raw[i])
        inp = item["inputs"]
        shifted = np.asarray(decode_signal(inp)*gain, dtype="<f8")
        inp["flight_f64le"] = base64.b64encode(shifted.tobytes()).decode("ascii")
        raw[i] = (json.dumps(item, allow_nan=False)+"\n").encode()
    out = tmp/"data"
    (out/"C/public").mkdir(parents=True)
    (out/"C/public/train.jsonl").write_bytes(b"".join(raw))
    (out/"C/public/validation.jsonl").symlink_to(src.with_name("validation.jsonl").resolve())
    (out/"C/baselines").symlink_to((data/"C/baselines").resolve())
    rng = np.random.default_rng(np.random.SeedSequence([seed, device]))
    order = np.sort(rng.choice(len(held), 25, replace=False))
    job = dict(device=device, seed=seed, size=len(held), indices=order.tolist(),
               train=bench.digest(b"".join(raw[i] for i in idx)),
               scored=bench.digest(b"".join(raw[i] for i in held[order])))
    return out, job


def probe(args, data, job, version):
    out = args.output/(version+"-d"+str(job["device"]))
    out.mkdir()
    bench.write(out/"manifest.json", dict(jobs=[job], packages={version: archive(version[1:])}))
    exe = Path(__file__).with_name("bench_random_v34.py")
    subprocess.run([sys.executable, exe, data, out, "--worker", "0", "--candidate", version,
                    "--reference", out, "--execute", "--weights", args.weights,
                    "--python", args.python, "--tokenizer", args.tokenizer], check=True)
    uri = sampler(args.weights)
    pair, scores, _ = inspect(out, job, version, archive(version[1:]), None, uri)
    log = bench.read(bench.folder(out, job, version), "rounds")
    checks = [r["results"].get(r["choice"], {}).get("review", {}) for r in log]
    rate = checks[2].get("rate", {})
    return pair, dict(scores=scores, active=rate.get("active"), weak=rate.get("weak_route"),
                      trend=rate.get("trend_active"), cadence=rate.get("cadence_active"),
                      interval=rate.get("interval_active"), validation=rate.get("trend_validation"),
                      followup=checks[4].get("trend_followup"))


def run(args):
    args.output.mkdir()
    result = []
    with TemporaryDirectory() as name, ThreadPoolExecutor(max_workers=3) as pool:
        tests = []
        for d, i, seed in CASES:
            tmp = Path(name)/str(d)
            tmp.mkdir()
            data, job = fixture(args.data, tmp, d, i, seed)
            tests.append([pool.submit(probe, args, data, job, v) for v in ("v46", "v47")])
        for old, new in tests:
            ref, a = old.result()
            other, b = new.result()
            assert ref == other
            result.append(dict(ver46=a, ver47=b))
    bench.write(args.output/"checked.json", result)


if __name__ == "__main__":
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    for key in ("python", "tokenizer", "weights"):
        cli.add_argument("--"+key, type=Path, required=True)
    cli.add_argument("--execute", action="store_true", required=True, help="60 paid sampler calls")
    run(cli.parse_args())
