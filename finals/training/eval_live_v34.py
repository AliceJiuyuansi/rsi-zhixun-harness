"""Paired audit of deployed ABC selectors. Calls require --execute, --audit only reads receipts.

Pass the v32 d3 A/B directory (private.json) and the v33 live root
(native/v33-0, brief/v33-0, ...). Keep the output private and separate
for each sampler and ZIP. Reusing an audited smoke subset sends no calls.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from state_check_v36 import state_ok
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from audit_folds_v22 import audit
from context_v21 import contextual
from replay_transfer import ROOT
from report_v17 import digest, lines, load


def check(condition, message):
    if not condition:
        raise ValueError(message)


def archive(version):
    path = ROOT / "dist" / f"lora_ver{version}.zip"
    stamp = digest(path)
    check(f"{stamp}  {path.name}" in (ROOT/"SHA256SUMS").read_text().splitlines(),
          "unverified ZIP")
    return stamp


def sampler(path):
    weights = load(path)
    uri = weights["uri"]
    matches = [r for r in weights["checkpoints"]["checkpoints"]
               if r["path"] == uri and r["checkpoint_type"] == "sampler"]
    check(len(matches) == 1 and uri.startswith(f"trio://{weights['run']}/sampler_weights/"),
          "sampler and training run mismatch")
    return uri


def validate_calls(calls, rounds, uri, brief=False):
    runs = {c["sampling_run"] for c in calls}
    check(len(runs) == 1 and all(runs), "missing or inconsistent sampling session")
    for c, r in zip(calls, rounds, strict=True):
        check(c["model"] == uri and not c.get("replayed") and c["input"] > 0,
              "unbound or reused sampler response")
        d, = r["calls"]
        messages = c["messages"]
        if brief:
            # Hash the complete native message as the submission saw it.
            check(messages == contextual(messages[-1:]), "incorrect maintenance brief")
            messages = messages[-1:]
        raw = json.dumps(messages, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        check(sha256(raw.encode()).hexdigest() == d["input_sha256"]
              and d["observation"] == json.loads(messages[-1]["content"])
              and d["raw"] == c["raw"][:600] and d["choice"] == r["choice"]
              and r["choice"] in r["allowed"] and state_ok(r),
              "sampler/SDK decision mismatch")
    return runs.pop()


def compare_ab(folder, ref, stamp, uri):
    info = load(folder/"summary.json")
    check(info["archive"] == stamp, "A/B used a different archive")
    ab, reference = load(folder/"private.json"), load(ref/"private.json")
    rounds = [r for key in "AB" for r in ab[key]["rounds"]]
    calls = lines(folder/"calls.jsonl")
    check(len(rounds) == len(calls) == 20, "incomplete A/B trace")
    run = validate_calls(calls, rounds, uri)
    result = {}
    for task, n in (("A", 475), ("B", 390)):
        x, y = ab[task], reference[task]
        a, b = x["rounds"], y["rounds"]
        check(x["samples"] == y["samples"] == n and len(a) == len(b) == 10
              and len(x["predictions"]) == len(y["predictions"]) == 5
              and all(r["dataset"] == task and not r["fallback_reason"] for r in a),
              "invalid A/B split or fallback")
        same = {k: [r[k] for r in a] == [r[k] for r in b]
                for k in ("choice", "checkpoint", "model_adopted", "train_sha256", "validation_sha256")}
        same["predictions"] = x["predictions"] == y["predictions"]
        result[task] = dict(samples=n, same=same, unchanged=all(same.values()),
                            actions=[r["choice"] for r in a],
                            adopted=[r["round"] for r in a if r["model_adopted"]])
    return run, result


def trajectory(sdk):
    fold, = lines(sdk/"fold.jsonl")
    rounds = lines(sdk/"rounds.jsonl")
    scores = lines(sdk/"scores.jsonl")
    final, = lines(sdk/"last.jsonl")
    online = lines(sdk/"online.jsonl")
    check(len(rounds) == 10 and [s["stage"] for s in scores] == [1, 2, 3, 4, 5]
          and [r["n"] for r in online] == [5]*5+[25], "incomplete trajectory")
    for k, (s, r) in enumerate(zip(scores+[final], online, strict=True)):
        check(r["n"] == s["n"] == len(r["error"]) and r["stage"] == (k+1 if k < 5 else "last")
              and math.isclose(np.sqrt(np.mean(np.square(r["error"]))), s["rmse"], abs_tol=1.e-9),
              "SDK RMSE mismatch")
    pairing = (fold, rounds[0]["parent_sha256"],
               [(r["train_sha256"], r["validation_sha256"]) for r in rounds])
    return pairing, rounds, scores, final, online


def fold_report(folder, ref, version, stamp, uri, kind, device):
    sdk = folder/"sdk"
    check((sdk/"zip.sha256").read_text().strip() == stamp, "unexpected C ZIP")
    pair, rounds, scores, last, online = trajectory(sdk)
    baseline, _, old, old_last, _ = trajectory(ref/"sdk")
    check(pair == baseline and pair[0]["held_device"] == device, "different parent or split")
    calls = lines(folder/"calls.jsonl")
    run = validate_calls(calls, rounds, uri, kind == "brief")
    history = []
    parent = pair[1]
    posterior = False
    for i, (r, call) in enumerate(zip(rounds, calls, strict=True)):
        check(r["round"] == i+1 and r["policy"] == f"lora_ver{version}"
              and r["parent_sha256"] == parent and len(r["results"]) <= 1
              and (not i or r["parent_id"] == rounds[i-1]["selected_id"]),
              "broken C checkpoint chain")
        c, = r["calls"]
        choice = r["choice"]
        action, = [key for key, value in c["mapping"].items() if value == choice]
        result = r["results"].get(choice, {})
        review = result.get("review", {})
        adopted = r["model_adopted"]
        check(adopted == (r["selected_id"] != r["parent_id"]), "inconsistent adoption")
        if adopted:
            if action in ("health", "curve", "robust", "scale", "flight"):
                check(result["engine"] == action, "different initial engine deployed")
            if action == "arrival":
                recovery = review["arrival"]["reason"] == "prior_recovery"
                check(result["renewal"] == review["renew"] == ("local" if recovery else "arrival")
                      and (not recovery or review["recovered"]), "incorrect arrival receipt")
            if action in ("local", "balance", "pace"):
                check(result["renewal"] == review["renew"] == action, "wrong update deployed")
            check(r["selected_id"] == r["candidate_id"] and not r["fallback_reason"]
                  and (r["signal"] != "update" or review["passed"]), "invalid adopted action")
            parent = result["sha256"]
            posterior = r["signal"] == "update" and result["observations"] > 0
        if i % 2:
            check("sha256:"+online[i//2]["checkpoint"] == parent, "scored stale model")
        delta = None
        if r.get("host_metric") is not None:
            delta = abs(result["value"]-r["host_metric"])
            check(r["host_abs_delta"] == delta and math.isfinite(delta), "bad host delta")
        history.append(dict(round=i+1, signal=r["signal"], action=action, choice=choice,
                            actionable=r["active_decision"], fallback=bool(r["fallback_reason"]),
                            trained=bool(r["completed_trial_steps"]), adopted=adopted,
                            outcome=r["outcome"], host_delta=delta, posterior=posterior,
                            observations=result.get("observations"), review=review.get("passed"),
                            engine=result.get("engine"), renewal=result.get("renewal"),
                            temporary=review.get("temporary"), recovered=review.get("recovered"),
                            carry=review.get("carry"), frontier=review.get("frontier"),
                            input_tokens=call["input"], output_tokens=call["output"]))
    check("sha256:"+online[-1]["checkpoint"] == parent, "final prediction mismatch")
    return run, dict(device=device, history=history, bias=[s["bias"] for s in scores],
                     stages=[s["rmse"] for s in scores], final=last["rmse"],
                     ref_stages=[s["rmse"] for s in old], ref_final=old_last["rmse"])


def summarize(folds):
    records = [r for f in folds for r in f["history"]]
    valid = [r for r in records if r["actionable"] and not r["fallback"]]
    updates = [r for r in valid if r["signal"] == "update"]
    accepted = [r for r in updates if r["adopted"]]
    checks = [r["host_delta"] for r in records if r["host_delta"] is not None]
    stages = np.array([f["stages"] for f in folds])
    before = np.array([f["ref_stages"] for f in folds])
    bias = np.array([f["bias"] for f in folds])
    rmse = lambda x: float(np.sqrt(np.mean(np.square(x))))
    def metrics(a, field):
        pooled = np.sqrt(np.mean(a**2, axis=0))
        return dict(stages=pooled.tolist(), pooled=rmse(a), worst_stage=float(pooled.max()),
                    worst_window=float(a.max()), final=rmse([f[field] for f in folds]))
    return dict(calls=len(records), tokens=sum(r["input_tokens"]+r["output_tokens"] for r in records),
                max_input=max(r["input_tokens"] for r in records),
                current=metrics(stages, "final"), v33=metrics(before, "ref_final"),
                wins_per_stage=(stages < before-1.e-7).sum(0).tolist(),
                losses_per_stage=(stages > before+1.e-7).sum(0).tolist(),
                bias=bias.mean(axis=0).tolist(),
                init=Counter(r["action"] for r in valid if r["signal"] == "init"),
                updates=Counter(r["action"] for r in updates),
                deployed_updates=Counter(r["action"] for r in accepted),
                temporary_enabled=Counter(r["action"] for r in accepted if r["temporary"]),
                recovered=sum(bool(r["recovered"]) for r in accepted),
                carry_passed=sum(bool(r["carry"]) for r in accepted),
                frontier_passed=sum(bool(r["frontier"]) for r in accepted),
                posterior_by_stage=[sum(f["history"][i]["posterior"] for f in folds)
                                    for i in (1, 3, 5, 7, 9)],
                trained=sum(r["trained"] for r in records), adopted=sum(r["adopted"] for r in records),
                outcomes=Counter(r["outcome"] for r in records), fallback=sum(r["fallback"] for r in records),
                host_checks=len(checks), max_host_delta=max(checks, default=None))


def run(args):
    out = args.output
    kinds = ["native", "brief"]
    if args.scope == "all":
        kinds.extend(["early", "middle", "late"])
    version = args.version
    stamp, ref_stamp = archive(version), archive(33)
    uri = sampler(args.weights)
    ref_ab_version = 35 if version == 36 else 32
    check(load(args.refab/"summary.json")["archive"] == archive(ref_ab_version),
          f"need v{ref_ab_version} reference")
    for kind in kinds:
        check((args.ref33/kind).resolve() != (out/kind).resolve() or version == 33,
              "do not write into the C reference")
    checkout = ROOT.parent if (ROOT.parent/".git").exists() else ROOT
    check(not out.resolve().is_relative_to(checkout), "private logs must stay outside the checkout")
    check((out/"ab").resolve() != args.refab.resolve(), "do not replace the A/B reference")
    load(args.refab/"private.json")
    # Each completed block must be valid on its own before reusing it.
    jobs = [("ab", None, out/"ab")]
    for kind in kinds:
        for device in range(4):
            ref = args.ref33/kind/f"v33-{device}"/"sdk"
            check((ref/"zip.sha256").read_text().strip() == ref_stamp, "bad v33 reference")
            trajectory(ref)
            jobs.append((kind, device, out/kind/f"v{version}-{device}"))

    sessions = set()
    summaries = {}
    folds = {kind: [] for kind in kinds}
    pending = []

    def collect(job):
        kind, device, folder = job
        if kind == "ab":
            run_id, ab = compare_ab(folder, args.refab, stamp, uri)
            summaries.update(ab)
        else:
            ref = args.ref33/kind/f"v33-{device}"
            run_id, fold = fold_report(folder, ref, version, stamp, uri, kind, device)
            folds[kind].append(fold)
        check(run_id not in sessions, "repeated sampling session")
        sessions.add(run_id)

    for job in jobs:
        if job[2].exists():
            collect(job)
        else:
            pending.append(job)
    count = sum(20 if k == "ab" else 10 for k, _, _ in pending)
    print(f"v{version} / {args.scope}: {len(jobs)-len(pending)} verified blocks, "
          f"{count} missing calls", flush=True)
    if not (args.execute or args.audit):
        return
    if pending:
        check(args.execute, "missing live blocks")
        check(args.data and args.data.is_dir() and args.python and args.python.is_file()
              and args.tokenizer and (args.tokenizer/"tokenizer.json").is_file(),
              "missing data, tokenizer or sampler interpreter")
        def launch(job):
            kind, device, folder = job
            folder.parent.mkdir(parents=True, exist_ok=True)
            script = "live_ab_v25.py" if kind == "ab" else "brief_sdk_v21.py"
            cmd = [sys.executable, "-B", ROOT/"training"/script, args.data, folder, args.weights,
                   args.tokenizer, args.python]
            if kind == "ab":
                cmd += ["--version", str(version)]
            else:
                mode = "sparse" if kind in ("native", "brief") else kind
                cmd += [f"v{version}", "--device", str(device), "--schedule", mode]
                if kind != "brief":
                    cmd.append("--native")
            with folder.with_suffix(".log").open("x") as log:
                subprocess.run(cmd+["--execute"], stdout=log, stderr=subprocess.STDOUT, check=True)
            return job
        with ThreadPoolExecutor(args.jobs) as pool:
            for job in pool.map(launch, pending):
                collect(job)
                print("verified", job[0], job[1], flush=True)
    for kind, rows in folds.items():
        rows.sort(key=lambda r: r["device"])
        result = audit(out/kind, args.weights, versions=(version,))[f"lora_ver{version}"]
        stats = summarize(rows)
        np.testing.assert_allclose(stats["current"]["stages"], result["stages"], atol=1.e-10, rtol=0.)
        summaries[kind] = stats
    # The brief repeats the sparse test, so never include it in the primary average.
    core = summarize([f for k in kinds if k != "brief" for f in folds[k]])
    same = all(summaries[k]["unchanged"] for k in "AB")
    summary = dict(version=version, archive=stamp, scope=args.scope, sessions=len(sessions),
                   calls=20+40*len(kinds), ab_unchanged=same, primary=core,
                   sampler_sha256=sha256(uri.encode()).hexdigest(), results=summaries, folds=folds)
    file = out/f"evaluation-{args.scope}.json"
    file.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    print("A/B unchanged", same, "C", json.dumps(core, allow_nan=False))
    check(same, "A or B changed, see the saved audit")
    check(all(not summaries[k]["outcomes"]["host_veto"] and not summaries[k]["fallback"]
              for k in kinds), "C host veto or fallback, see the saved audit")


if __name__ == "__main__":
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("scope", choices=("smoke", "all"))
    for name in ("output", "weights", "refab", "ref33"):
        cli.add_argument(name, type=Path)
    for name in ("data", "tokenizer", "python"):
        cli.add_argument("--"+name, type=Path)
    cli.add_argument("--version", type=int, default=34)
    cli.add_argument("--jobs", type=int, choices=range(1, 9), default=4)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true", help="make missing paid sampler calls")
    mode.add_argument("--audit", action="store_true", help="verify existing runs only")
    run(cli.parse_args())
