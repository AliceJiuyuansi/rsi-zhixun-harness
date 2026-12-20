"""Reconcile the v32 panel, real sampler replies, SDK checkpoints and paired folds."""
from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from audit_folds_v22 import audit as audit_folds
from context_v21 import packaged_selector
from report_v17 import digest, lines, load
from trio_audit_v29 import check_live, check_training
from trio_audit_v31 import b_diagnostics, check_calls, paired
from trio_panel_v31 import validate
from trio_panel_v32 import PRIOR, VERSION


def folds(reference, live, weights):
    result = {}
    uri = load(weights)["uri"]
    for mode in ("native", "brief"):
        metrics = audit_folds(live/mode, weights, versions=(32,))[VERSION]
        control, picked, adopted = [], Counter(), Counter()
        predictions = []
        for i in range(4):
            left = reference/mode/f"v31-{i}"/"sdk"
            right = live/mode/f"v32-{i}"/"sdk"
            if (left/"fold.jsonl").read_bytes() != (right/"fold.jsonl").read_bytes():
                raise ValueError("different held device or future rows")
            rounds = lines(right/"rounds.jsonl")
            paired(lines(left/"rounds.jsonl"), rounds)
            check_calls(lines(right.parent/"calls.jsonl"), rounds, uri)
            predictions.append(lines(right/"scores.jsonl"))
            control.append([r["rmse"] for r in lines(left/"scores.jsonl")])
            for r in rounds:
                k = r["signal"]+"-"+r["choice"]
                picked[k] += 1
                adopted[k] += int(r["model_adopted"])
        test = np.array([r["stages"] for r in metrics["folds"]])
        ref = np.array(control)
        teacher = np.array([[r["teacher_rmse"] for r in row] for row in predictions])
        metrics.update(teacher=np.sqrt((teacher**2).mean(0)).tolist(),
                       bias=np.mean([[r["bias"] for r in row] for row in predictions], axis=0).tolist(),
                       max_abs_delta=max(r["max_abs_delta"] for row in predictions for r in row),
                       prediction_cpu=sum(r["prediction_cpu"] for row in predictions for r in row))
        metrics.update(choices=picked, adopted=adopted, baseline=np.sqrt((ref**2).mean(0)).tolist(),
                       better=(test < ref-1.e-8).sum(0).tolist(), worse=(test > ref+1.e-8).sum(0).tolist(),
                       per_device_delta=(test-ref).tolist())
        result[mode] = metrics
    return result


def diagnostics(meta, samples):
    chosen = {s["id"]: s for s in samples}
    out = {}
    for retry in (False, True):
        rows = [r for r in meta if r["task"] == "C" and r["split"] == "dev"
                and bool(r["obs"].get("failed")) == retry]
        if not rows:
            continue
        actions = [chosen[r["id"]]["choice"] for r in rows]
        # Effective risk includes review vetoes, several frozen forecast
        # horizons and downside risk. It is not a replay RMSE.
        values = [r["effective"] for r in rows]
        out["retry" if retry else "update"] = dict(
            n=len(rows), hits=sum(c == r["label"] for c, r in zip(actions, rows, strict=True)),
            actions=Counter(actions), targets=Counter(r["label"] for r in rows),
            selected=np.mean([v[c] for c, v in zip(actions, values, strict=True)]),
            hold=np.mean([v["A8"] for v in values]), oracle=np.mean([min(v.values()) for v in values]))
    return out


def run(args):
    folder, reference, name = args.folder, args.reference, args.name
    panel, adapter, live = folder/"panel", folder/name, folder/("live-"+name)
    receipt = load(folder/"receipts"/name/"record.json")
    selector, archive = packaged_selector(32)
    meta, trace, uri, result = check_training(panel, adapter, receipt, archive, VERSION)
    if (trace["oracle"] != digest(args.oracle) or load(args.oracle)["archive"] != archive
            or trace["prior"] != PRIOR or digest(args.prior/"meta.json") != PRIOR):
        raise ValueError("oracle or prior mismatch")
    ab = [r for r in meta if r["task"] in ("A", "B")]
    if ab != [r for r in load(args.prior/"meta.json") if r["task"] in ("A", "B")]:
        raise ValueError("changed A/B supervision")
    for r in meta:
        validate(selector, r)
    if trace["c_ids"] != [r["id"] for r in meta if r["task"] == "C" and r["split"] == "train"]:
        raise ValueError("C draws differ from source")
    result.update(archive=archive, oracle=trace["oracle"], counts=load(panel/"audit.json")["counts"])
    result.update(check_live(SimpleNamespace(live=live, run=adapter, ab_reference=reference/"ab"),
                             meta, selector, uri))
    if load(live/"ab/summary.json")["archive"] != archive:
        raise ValueError("different replay ZIP")
    ref_ab, cur_ab = load(reference/"ab/private.json"), load(live/"ab/private.json")
    ab_calls, ref_calls = lines(live/"ab/calls.jsonl"), lines(reference/"ab/calls.jsonl")
    for i, task in enumerate(("A", "B")):
        rounds = cur_ab[task]["rounds"]
        matches = paired(ref_ab[task]["rounds"], rounds)
        calls = ab_calls[i*10:(i+1)*10]
        matches["sent"] = sum(r["messages"] == c["messages"]
                              for r, c in zip(ref_calls[i*10:(i+1)*10], calls, strict=True))
        result[task].update(matches=matches, tokens=check_calls(calls, rounds, uri),
                            steps=sum(r["completed_trial_steps"] for r in rounds),
                            choices=[r["choice"] for r in rounds],
                            adopted=[r["round"] for r in rounds if r["model_adopted"]])
        result[task+"_unchanged"] = all(v == 10 for v in matches.values()) and result[task]["predictions"]
    result["C"] = folds(reference, live, adapter/"weights.json")
    for key, task in (("full", "C"), ("bearing", "B")):
        calls, rounds = lines(live/key/"calls.jsonl"), lines(live/key/"rounds.jsonl")
        ref = lines(reference/key/"rounds.jsonl")
        if (len(calls) != 2 or any(r["policy"] != VERSION for r in rounds)
                or [r["train_sha256"] for r in ref] != [r["train_sha256"] for r in rounds]):
            raise ValueError("different source in full probe")
        result[task]["full"] = dict(choices=[r["choice"] for r in rounds],
                                    adopted=[r["model_adopted"] for r in rounds],
                                    fallback=sum(bool(r["fallback_reason"]) for r in rounds),
                                    tokens=check_calls(calls, rounds, uri), matches=paired(ref, rounds))
    samples = lines(adapter/"sampler.jsonl")
    result["B"]["diagnostics"] = b_diagnostics(meta, samples)
    result["C"]["diagnostics"] = diagnostics(meta, samples)
    return result


if __name__ == "__main__":
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for key in ("folder", "prior", "reference", "oracle"):
        cli.add_argument(key, type=Path)
    cli.add_argument("name")
    print(json.dumps(run(cli.parse_args()), allow_nan=False, indent=2))
