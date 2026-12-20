"""Fit the C decision panel from v4 training records and the verified release.

Pair cold readouts on identical parents. Compare accepted updates at several
future horizons, preserving failed attempts as alternative menus. Each state
contains only information available at decision time. No public validation or
competition telemetry is read here.
"""
from argparse import ArgumentParser
from collections import Counter
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import robust_v21 as protocol
from trio_panel_v29 import AB, ROOT, WEIGHT, add, digest, pinned_ab

VERSION = "lora_ver30"
SCHEDULES = ("early", "early_gaps", "stagger", "block_0", "block_1", "block_2",
             "middle_gaps", "late_gaps", "late")
RISK = .20
MARGIN = .01


def regret_loss(mse, weights):
    """Penalty only for moves that are worse than holding on some horizon."""
    parent = np.asarray(mse["A8"])
    return {k: np.average(v, weights=weights)+RISK*max(0., np.max(v-parent))
            for k, v in mse.items()}


def finalize(book, prior):
    for row in book.values():
        risk = {k: float(np.sqrt(np.mean(x))) for k, x in row.pop("errors").items()}
        is_cold = row["obs"]["signal"] == "init"
        # Cold prompts only describe the source fleet. Shrink each single
        # held device vote toward pooled out-of-fold risk. A single unusual
        # device cannot define the full-source prompt on its own.
        if is_cold:
            adjusted = {k: float(np.sqrt((risk[k]**2+2*prior[k])/3)) for k in risk}
        else:
            adjusted = risk
        best = min(adjusted, key=lambda k: (adjusted[k], k != "A7"))
        # Charge a minimum improvement for the cost of a fitted branch.
        # This is a label margin, not a conversion to the contest CPU score.
        if adjusted[best] >= (1.-MARGIN)*adjusted["A8"]:
            best = "A8"
        yield dict(row, effective=risk, before=risk["A8"], label=best,
                   adjusted=adjusted)


def update_panel(model, x, y, fit, audit, raw, blocks, offsets, uid, split, book):
    import drift
    import device_state as state
    from evidence import TrainingSplit

    train_ids, checks = list(fit), list(audit)
    consumed = len(fit)
    history = []  # only for the offline trace
    for j, block in enumerate(blocks[:-1]):
        # All five rows have been predicted. Release four for training and
        # one for audit, preserving rows from previously declined updates.
        train_ids.extend(np.delete(block, offsets[j]))
        checks.append(block[offsets[j]])
        train = TrainingSplit(x=x[train_ids], y=y[train_ids], projected=True,
                              sha256=digest(b"".join(raw[i] for i in train_ids)),
                              new=np.arange(len(train_ids)) >= consumed)
        val = dict(x=x[checks], y=y[checks], projected=True,
                   new=np.arange(len(checks)) == len(checks)-1)
        before = drift.measure(model, val)
        menu = drift.updates("C", model.meta["signal_v5"], int(train["new"].sum()))
        fleet = state.evidence(model, train)
        deployed = {"A8": model}
        for k, spec in menu.items():
            child = state.fit(model, train, spec)
            _, verdict = drift.select_update("C", model, child, train, before, val)
            passed = verdict["passed"] and verdict.get("validation", True)
            deployed[k] = child if passed else model

        horizon = blocks[j+1:]
        mse = {}
        for k, candidate in deployed.items():
            pred = state.predict(candidate.meta["signal_v5"], x[horizon.ravel()])
            mse[k] = ((pred.reshape(horizon.shape)-y[horizon])**2).mean(1)
        risk = regret_loss(mse, .5**np.arange(len(horizon)))
        rejected = [k for k in menu if deployed[k] is model]
        # Include all full menus, even exact ties, for the decision audit.
        for failed in [None, *rejected]:
            add(book, f"{uid}-{j}-{failed}", split, "update", menu, fleet, risk, failed)
        history.append(dict(train=train["sha256"], rejected=rejected,
                            mse={k: v.tolist() for k, v in mse.items()}))
        if deployed["A7"] is not model:
            consumed = len(train_ids)
            model = deployed["A7"]
    return history


def generate(data, tmp, seed, draws):
    import decision
    import drift
    import device_state as state
    import signals
    from baselines.data import read_dataset
    from baselines.model import Model
    from evidence import TrainingSplit

    if decision.VERSION != VERSION:
        raise ValueError("wrong release")
    path = data/"C/public/train.jsonl"
    raw = path.read_bytes().splitlines(keepends=True)
    source = read_dataset(path, "regression", [], extend=True)
    x, y = source["x"], source["y"]
    units = state.sections(y)
    if len(units) != 4 or min(map(len, units)) < 50 or len(y) != len(raw):
        raise ValueError("expected four v4 C training devices")
    cfg = json.loads((data/"C/baselines/configs/C.json").read_bytes())
    settings = {k: cfg[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}
    width = len(source["paths"])
    files = SimpleNamespace(train_path=tmp/"fit.jsonl", validation_path=tmp/"audit.jsonl")

    def starter(fit):
        base = Model("regression", source["paths"], [], x[fit, :width], y[fit], **settings)
        base.meta["profile"] = "C"
        base.fit(x[fit, :width], y[fit], cfg["epochs"])
        return base

    book, traces, cold = {}, [], []
    add(book, "c-hold", "train", "hold", {}, [], {"A8": 0.})
    for device, unit in enumerate(units):
        fit = np.concatenate([g for i, g in enumerate(units) if i != device])
        files.train_path.write_bytes(b"".join(raw[i] for i in fit))
        stats = {}
        train = TrainingSplit(read_dataset(files.train_path, "regression", [], extend=True, stats=stats),
                              condition=stats)
        base = starter(fit)
        choices, _ = drift.menu(base.meta, train["sha256"], {"rmse": 0.}, [], 1, 0)
        if list(choices) != [*state.INITIAL, "A8"]:
            raise ValueError("initial menu mismatch")
        ids = np.r_[unit[:10], unit[np.linspace(0, len(unit)-1, 25).round().astype(int)[:10]]]
        pred = {k: state.fit(base, train, spec).predict(x[ids]) for k, spec in state.INITIAL.items()}
        pred["A8"] = base.predict(x[ids, :width])
        losses = {k: ((v-y[ids]).reshape(2, 2, 5)**2).mean(2) for k, v in pred.items()}
        mse = {k: float(np.average(v.mean(0), weights=WEIGHT)) for k, v in losses.items()}
        cold.append(mse)
        traces.append(dict(id=f"init-{device}", train=train["sha256"], held=[device],
                           early_sparse={k: v.tolist() for k, v in losses.items()}, mse=mse))
        fleet = state.evidence(base, train)
        for failed in [None, *state.INITIAL]:
            add(book, f"init-{device}-{failed}", "train", "init", state.INITIAL, fleet, mse, failed)
    prior = {k: float(np.mean([m[k] for m in cold])) for k in cold[0]}
    full = starter(np.arange(len(y)))
    stats = {}
    all_train = TrainingSplit(read_dataset(path, "regression", [], extend=True, stats=stats), condition=stats)
    fleet = state.evidence(full, all_train)
    for failed in [None, *state.INITIAL]:
        add(book, f"full-init-{failed}", "train", "init", state.INITIAL, fleet, prior, failed)

    protocol.CASES = SCHEDULES
    for held in protocol.FOLDS:
        split = "dev" if 3 in held else "train"
        fit, audit = protocol.inner_split(units, held, seed)
        files.train_path.write_bytes(b"".join(raw[i] for i in fit))
        files.validation_path.write_bytes(b"".join(raw[i] for i in audit))
        base = starter(fit)
        train, val = drift.splits(base, files, tmp)
        score = signals.measure(base, val)
        trials = {}
        for k, spec in state.INITIAL.items():
            child = state.fit(base, train, spec)
            check = signals.measure(child, val)
            if check["rmse"] < score["rmse"] and signals.guard(score, check):
                trials[k] = child, drift.project(child, x)
        for rep in range(draws if split == "train" else 1):
            for j, case in enumerate(SCHEDULES):
                trace, _, offsets = protocol.plan(units, held, case, seed+rep)
                if case == "stagger" and len(held) == 1:
                    unit = units[held[0]]
                    trace = unit[np.linspace(0, len(unit)-1, 25).round().astype(int)]
                origin = list(state.INITIAL)[(j+sum(held)+rep) % len(state.INITIAL)]
                if origin not in trials:
                    continue
                uid = f"c-{''.join(map(str, held))}-{rep}-{j}-{origin}"
                history = update_panel(*trials[origin], y, fit, audit, raw, trace.reshape(5, 5),
                                       offsets, uid, split, book)
                traces.append(dict(id=uid, held=held, seed=seed+rep, split=split, case=case,
                                   origin=origin, train=train["sha256"], history=history))
    return list(finalize(book, prior)), traces, source["sha256"]


def main():
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for key in ("data", "ab_labels", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--seed", type=int, default=3030)
    cli.add_argument("--draws", type=int, default=3)
    args = cli.parse_args()
    if args.draws < 1:
        cli.error("--draws must be positive")
    archive = ROOT/"dist"/(VERSION+".zip")
    checksum = digest(archive.read_bytes())
    if f"{checksum}  {archive.name}" not in (ROOT/"SHA256SUMS").read_text().splitlines():
        raise ValueError("unverified ZIP")
    with TemporaryDirectory() as folder:
        with ZipFile(archive) as z:
            z.extractall(folder)
        sys.path.insert(0, str(Path(folder)/"src"))
        rows = pinned_ab(args.ab_labels)
        c, traces, train_digest = generate(args.data, Path(folder), args.seed, args.draws)
        rows.extend(c)
    if any(len(set(r[k] for r in rows)) != len(rows) for k in ("id", "prompt")):
        raise ValueError("duplicate rows")
    args.output.mkdir(parents=True, exist_ok=False)
    counts = Counter("-".join([r["split"], r["task"], r["obs"]["signal"], r["label"]]) for r in rows)
    audit = dict(policy=VERSION, archive=checksum, seed=args.seed, draws=args.draws, weights=WEIGHT,
                 risk=RISK, margin=MARGIN, cases=SCHEDULES, data=train_digest, ab_labels=AB, counts=counts)
    for key, name, items in (("sha256", "meta", rows), ("trace_sha256", "traces", traces)):
        payload = (json.dumps(items, ensure_ascii=False, allow_nan=False)+"\n").encode()
        (args.output/f"{name}.json").write_bytes(payload)
        audit[key] = digest(payload)
    (args.output/"audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(counts, ensure_ascii=False))


if __name__ == "__main__":
    main()
