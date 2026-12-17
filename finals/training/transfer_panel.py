"""B/C counterfactuals on training trajectories only. Offline, never part of a submission."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
# Keep the v6 supervision and its original action definitions reproducible.
sys.path.insert(0, str(ROOT / "variants/lora_ver6/src"))
from baselines.data import read_dataset
from baselines.model import Model
from evidence import TrainingSplit
import drift
import selector
import signals


def evaluate(errors):
    return float(np.sqrt(np.mean(errors**2)))


def panel(k, source):
    path = source / k / "public/train.jsonl"
    # Each C flight contributes its own condition normal equations so the held-out
    # engine never enters the reference fit. Rebuild each fold from its own rows.
    data = read_dataset(path, "regression", [], extend=True)
    x, y = data["x"], data["y"]
    idx = np.arange(len(y))
    if k == "C":
        from baselines.data import decode_signal
        groups = np.split(idx, np.flatnonzero(np.diff(y) > 0) + 1)
        rows = []
        for line in path.open():
            stats = dict(gram=np.zeros((26, 26)), rhs=np.zeros((26, 2)))
            signals.features(decode_signal(json.loads(line)["inputs"]), stats)
            rows.append(stats)
        assert all(y[g[-1]] == 0 for g in groups)
    else:
        groups = np.array_split(idx, 5)
    for fold, hold in enumerate(groups):
        outer = np.setdiff1d(idx, hold)
        for seed in (417, 634):
            order = np.random.default_rng(seed).permutation(outer)
            audit, base = np.split(order, [max(1, len(order)//6)])
            train = TrainingSplit(x=x[base], y=y[base], sha256=hashlib.sha256(base.tobytes()).hexdigest())
            if k == "C":
                train["condition"] = {name: sum(rows[i][name] for i in base) for name in ("gram", "rhs")}
            n = len(data["paths"])
            initial = Model("regression", data["paths"], [], x[base, :n], y[base],
                            hidden=12, batch_size=32 if k == "C" else 128, seed=seed)
            initial.meta["profile"] = k
            initial.fit(x[base, :n], y[base], 5 if k == "C" else 25)
            parent = initial
            chunks = np.array_split(hold, 5)
            for stage, future in enumerate(chunks):
                code = f"{k}-{fold}-{seed}-{stage}"
                if stage == 0:
                    stats = signals.measure(parent, dict(x=x[audit], y=y[audit]))
                    pending = train
                    count = 0
                else:
                    previous = chunks[stage-1]
                    fresh, incoming = previous[::5], np.delete(previous, np.arange(0, len(previous), 5))
                    vi = np.r_[audit, fresh]
                    val = dict(projected=True, x=drift.project(parent, x[vi]), y=y[vi],
                               new=np.isin(vi, fresh))
                    stats = drift.measure(parent, val)
                    count = len(incoming)
                    pending = TrainingSplit(projected=True, x=drift.project(parent, x[incoming]),
                                            y=y[incoming], new=np.ones(count, bool), sha256=code)
                plans, obs = drift.menu(parent.meta, pending["sha256"], stats, [], 2*stage+1, count)
                obs = selector.small(obs)
                candidates, scores, gates = {}, {}, {}
                for choice, spec in plans.items():
                    child = drift.fit(parent, pending, spec)
                    candidates[choice] = child
                    scores[choice] = evaluate(child.predict(x[future])-y[future])
                    if stage:
                        result = drift.measure(child, val)
                        gates[choice] = drift.gate(stats, result) and signals.guard(stats, result)
                    else:
                        gates[choice] = True
                baseline = evaluate((parent.predict(x[future]) if stage else
                                     parent.predict(x[future, :n]))-y[future])
                effective = {k: v if gates[k] else baseline for k, v in scores.items()}
                # If both configurations are vetoed, teach the lower-error proposal.
                label = min(scores, key=lambda key: (effective[key], scores[key]))
                yield dict(id=code, task=k, stage=stage, seed=seed, fold=fold, obs=obs,
                           split="dev" if fold == len(groups)-1 else "train",
                           label=label, rmse=scores, effective=effective, gate=gates, before=baseline,
                           source=data["sha256"], prompt=hashlib.sha256(
                               selector.dump(selector.transfer_messages(obs)).encode()).hexdigest())
                # Fixed reference policy, no lookahead when building the next state.
                ref = "A0"
                if gates[ref]:
                    parent = candidates[ref]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("dest", type=Path)
    args = ap.parse_args()
    args.dest.mkdir(parents=True, exist_ok=False)
    result = [r for task in "BC" for r in panel(task, args.data)]
    output = args.dest / "meta.json"
    output.write_text(selector.dump(result))
    (args.dest / "audit.json").write_text(selector.dump(dict(policy="lora_ver6",
        sha256=hashlib.sha256(output.read_bytes()).hexdigest(), count=len(result))))
    for task in "BC":
        for subset in ("train", "dev"):
            for mode in (0, 1):
                rows = [r for r in result if r["task"] == task and r["split"] == subset and bool(r["stage"]) == mode]
                summary = [np.mean([r["before"] for r in rows]), np.mean([r["rmse"]["A0"] for r in rows]),
                           np.mean([min(r["rmse"].values()) for r in rows])]
                print(task, subset, mode, len(rows), np.round(summary, 3), sum(r["label"] != "A0" for r in rows))
