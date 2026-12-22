"""Paired SDK probe of C's trajectory observers on source-gain perturbations.

Targeted fixtures chosen to exercise the rare condition, not for estimating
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


# All short-life activations at position zero in the two development
# panels without reweighting the fleet. They share the same held device.
SHORT_CASES = [(2, i, 17763717) for i in (1, 2, 8)]


def short_gain(h, train, device, perturbation, start):
    from bench_release_v44 import ds, life_state, physical
    z = life_state._flight(h, train["x"])-h["mean"]
    y = train["y"]
    centers = np.stack([np.median(z[g[y[g]>.75*y[g].max()]], axis=0)
                        for g in ds.sections(y)])
    centers -= centers.mean(0)
    rng = np.random.default_rng([start, device, 0])
    changes = [np.zeros(12)]
    for _ in range(4):
        coeff = rng.normal(size=len(centers))
        shift = (coeff/np.linalg.norm(coeff))@centers * rng.uniform(.5, 2.)
        changes.extend((shift, -shift))
    return physical(changes[perturbation])


def fixture(data, tmp, device, perturbation, seed, short=False, start=17763715):
    from bench_release_v44 import decode_signal, ds, fit_start, read_dataset, shifts
    src = data/"C/public/train.jsonl"
    raw = src.read_bytes().splitlines(keepends=True)
    cfg = json.loads((data/"C/baselines/configs/C.json").read_bytes())
    y = read_dataset(src, "regression", [], extend=True)["y"]
    held = ds.sections(y)[device]
    idx = np.setdiff1d(np.arange(len(raw)), held)
    parent, train = fit_start(tmp, raw, idx, cfg)
    model = ds.fit(parent, train, ds.COLD38["A16"])
    h = model.meta["signal_v5"]
    gain = short_gain(h, train, device, perturbation, start) if short else list(shifts(h, train))[perturbation-1][1]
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
    out = args.output/(version+"-d"+str(job["device"])+("-p"+str(job["change"]) if args.short_plan else ""))
    out.mkdir()
    bench.write(out/"manifest.json", dict(jobs=[job], packages={version: archive(version[1:])}))
    exe = Path(__file__).with_name("bench_random_v34.py")
    weights = args.incumbent if version == "v47" else args.weights
    subprocess.run([sys.executable, exe, data, out, "--worker", "0", "--candidate", version,
                    "--reference", out, "--execute", "--weights", weights,
                    "--python", args.python, "--tokenizer", args.tokenizer], check=True)
    uri = sampler(weights)
    pair, scores, _ = inspect(out, job, version, archive(version[1:]), None, uri)
    log = bench.read(bench.folder(out, job, version), "rounds")
    checks = [r["results"].get(r["choice"], {}).get("review", {}) for r in log]
    rate = checks[2].get("rate", {})
    return pair, dict(scores=scores, active=rate.get("active"), weak=rate.get("weak_route"),
                      trend=rate.get("trend_active"), cadence=rate.get("cadence_active"),
                      interval=rate.get("interval_active"),
                      gain=rate.get("gain"), local=rate.get("local_active"),
                      strength=rate.get("local_gain"), mode=rate.get("window_mode"),
                      validation=rate.get("trend_validation"),
                      observer=checks[2].get("atlas52"),
                      actions=[r["choice"] for r in log], next_batch=checks[4].get("followup52"),
                      followup=checks[4].get("trend_followup"))


def run(args):
    assert archive("47") == "95d3d9cb74bf850f18379088cbb72982cb0a980697c0eeda19178d89aa1660e4"
    args.output.mkdir()
    result = []
    with TemporaryDirectory() as name, ThreadPoolExecutor(max_workers=3) as pool:
        tests = []
        # First development activation of the overlap branch in the
        # original fleet with validation in the first slot.
        cases = [(2, 2, 9843363)] if args.overlap else SHORT_CASES if args.short_plan else CASES
        if args.original:
            cases = [(d, 0, 9575361) for d in range(4)]
        for d, i, seed in cases:
            tmp = Path(name)/f"{d}-{i}"
            tmp.mkdir()
            data, job = fixture(args.data, tmp, d, i, seed, args.short_plan or args.overlap or args.original,
                                9843361 if args.overlap else 17763715)
            if args.short_plan:
                job["change"] = i
            tests.append([pool.submit(probe, args, data, job, v) for v in ("v47", "v52")])
        for old, new in tests:
            ref, a = old.result()
            other, b = new.result()
            assert ref == other
            result.append(dict(T01=a, ver52=b))
    bench.write(args.output/"checked.json", result)


if __name__ == "__main__":
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    for key in ("python", "tokenizer", "weights", "incumbent"):
        cli.add_argument("--"+key, type=Path, required=True)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--original", action="store_true", help="four unperturbed training devices")
    modes.add_argument("--overlap", action="store_true", help="one development pair")
    modes.add_argument("--short-plan", action="store_true", help="use short-life fixtures from the development panel")
    cli.add_argument("--execute", action="store_true", required=True, help="20 paid sampler calls for overlap, 80 for original, otherwise 60")
    run(cli.parse_args())
