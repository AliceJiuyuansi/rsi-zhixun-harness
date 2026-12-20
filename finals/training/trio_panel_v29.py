"""Cross-fitted C action supervision for the ver29 sampler, using only v4 training rows.

The cold query identifies a *source fleet*. Future devices, their health and
their scores are not observable until release. Marginalize their losses for
each query before choosing a label. The dev rows are prompt diagnostics.
All four devices contribute to the training-only cross-fit of the full fleet.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

import robust_v21 as protocol

ROOT = Path(__file__).resolve().parents[1]
VERSION = "lora_ver29"
AB = "0b1c8cee9465de6cea90e7048c4c9a4330472af978878f181cb3e8a3a637722c"
WEIGHT = [.50, .26]
SCHEDULES = ("early", "early_gaps", "stagger", "block_0", "block_1", "block_2")


def digest(raw):
    return sha256(raw).hexdigest()


def prompt(obs):
    import selector
    return digest(selector.dump(selector.transfer_messages(obs)).encode())


def pinned_ab(folder):
    raw = (folder/"meta.json").read_bytes()
    if digest(raw) != AB or json.loads((folder/"audit.json").read_bytes())["sha256"] != AB:
        raise ValueError("expected the verified ver25 training-derived A/B labels")
    rows = [r for r in json.loads(raw) if r["task"] in ("A", "B")]
    if (Counter(r["split"] for r in rows) != {"train": 70, "dev": 10}
            or any(prompt(r["obs"]) != r["prompt"] for r in rows)):
        raise ValueError("A/B prompt drift")
    return rows


def add(book, uid, split, signal, menu, fleet, mse, failed=None):
    import selector
    choices = {k: v for k, v in menu.items() if k != failed}
    choices["A8"] = None
    obs = dict(task="C", signal=signal, choices=choices, fleet=fleet, clock=True,
               typed=True, word=True, route=True, voluntary=True, robust=True, compact=True)
    if failed:
        obs["failed"] = [failed]
    obs = selector.small(obs)
    key = prompt(obs)
    row = book.setdefault(key, dict(id=uid, task="C", split=split, obs=obs, prompt=key,
                                    errors={k: [] for k in choices}))
    if row["split"] != split:
        # Prefer training rows, ignore duplicates on dev.
        if row["split"] == "train":
            return
        del book[key]
        return add(book, uid, split, signal, menu, fleet, mse, failed)
    for k in choices:
        row["errors"][k].append(float(mse[k]))


def finish(book, prior):
    for row in book.values():
        effective = {k: float(np.sqrt(np.mean(x))) for k, x in row.pop("errors").items()}
        # If two cold readouts coincide, tie-break by their four-engine
        # out-of-fold risk, never by the incidental menu order.
        best = min(effective, key=lambda k: (effective[k], prior[k] if row["obs"]["signal"] == "init" else 0.))
        if effective[best] >= .99*effective["A8"]:
            best = "A8"
        yield dict(row, effective=effective, before=effective["A8"], label=best)


def rollout(first, x, y, fit, audit, raw, blocks, offsets, uid, split, record):
    """Use the deployed veto and a fixed joint-update path for every cold candidate."""
    import drift
    import device_state as state
    from evidence import TrainingSplit
    parent = first
    train_ids, checks = list(fit), list(audit)
    consumed = len(fit)
    running = sha256(b"".join(raw[i] for i in fit))
    errors = []

    def loss(model, ids):
        return float(np.mean((state.predict(model.meta["signal_v5"], x[ids])-y[ids])**2))

    for stage, block in enumerate(blocks):
        errors.append(loss(parent, block))
        if stage == 4:
            break
        added = np.delete(block, offsets[stage])
        train_ids.extend(added)
        checks.append(block[offsets[stage]])
        running.update(b"".join(raw[i] for i in added))
        train = TrainingSplit(x=x[train_ids], y=y[train_ids], projected=True, sha256=running.hexdigest(),
                              new=np.arange(len(train_ids)) >= consumed)
        val = dict(x=x[checks], y=y[checks], projected=True, new=np.arange(len(checks)) == len(checks)-1)
        before = drift.measure(parent, val)
        menu = drift.updates("C", parent.meta["signal_v5"], int(train["new"].sum()))
        models = {"A8": parent}
        for k in menu:
            child = state.fit(parent, train, menu[k])
            _, verdict = drift.select_update("C", parent, child, train, before, val)
            passed = verdict["passed"] and verdict.get("validation", True)
            models[k] = child if passed else parent
        # Score frozen readouts at multiple horizons. Future loss only
        # constructs labels, never the prompt, gate or factual trajectory.
        fleet = state.evidence(parent, train)
        horizon = blocks[stage+1:]
        weights = .5**np.arange(len(horizon))
        scores = {k: np.average([loss(m, ids) for ids in horizon], weights=weights)
                  for k, m in models.items()}
        rejected = [k for k in menu if models[k] is parent]
        # When both candidates fail, the full-menu losses are identical.
        # Keep the retry outcome, but do not teach a counterfactual tie.
        for failed in ([None] if len(rejected) < len(menu) else []) + rejected:
            add(record, f"{uid}-{stage}-{failed}", split, "update", menu, fleet, scores, failed)
        if models["A7"] is not parent:
            consumed = len(train_ids)
            parent = models["A7"]
    return errors


def generate(data, tmp, seed):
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
    original = read_dataset(path, "regression", [], extend=True)
    x, y = original["x"], original["y"]
    units = state.sections(y)
    if len(units) != 4 or min(map(len, units)) < 50 or len(y) != len(raw):
        raise ValueError("expected v4 C training file")
    cfg = json.loads((data/"C/baselines/configs/C.json").read_bytes())
    settings = {k: cfg[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}
    width = len(original["paths"])
    files = SimpleNamespace(train_path=tmp/"fit.jsonl", validation_path=tmp/"audit.jsonl")

    def starter(fit):
        base = Model("regression", original["paths"], [], x[fit, :width], y[fit], **settings)
        base.meta["profile"] = "C"
        base.fit(x[fit, :width], y[fit], cfg["epochs"])
        return base

    book, traces = {}, []
    add(book, "c-hold", "train", "hold", {}, [], {"A8": 0.})
    # Cold supervision requires three complete sources. Thinning those
    # trajectories changes the transient estimates. No public validation is
    # used: compare the fitted readouts on two unseen starts before adaptation.
    cold = []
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
        sparse = unit[np.linspace(0, len(unit)-1, 25).round().astype(int)[:10]]
        ids = np.r_[unit[:10], sparse]
        pred = {k: state.fit(base, train, spec).predict(x[ids]) for k, spec in state.INITIAL.items()}
        pred["A8"] = base.predict(x[ids, :width])
        losses = {k: np.mean((v-y[ids]).reshape(2, 2, 5)**2, axis=2) for k, v in pred.items()}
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

    # For local actions, reserve one fifth of the source engines' rows for
    # the actual acceptance checks. Future labels score only after the gate.
    protocol.CASES = SCHEDULES
    for held in protocol.FOLDS:
        split = "dev" if 3 in held else "train"
        key = "c-"+"".join(map(str, held))
        fit, audit = protocol.inner_split(units, held, seed)
        files.train_path.write_bytes(b"".join(raw[i] for i in fit))
        files.validation_path.write_bytes(b"".join(raw[i] for i in audit))
        base = starter(fit)
        train, val = drift.splits(base, files, tmp)
        metric = signals.measure(base, val)
        trials = {}
        for k, spec in state.INITIAL.items():
            child = state.fit(base, train, spec)
            trial = signals.measure(child, val)
            if trial["rmse"] < metric["rmse"] and signals.guard(metric, trial):
                trials[k] = child, drift.project(child, x)
        for j, case in enumerate(SCHEDULES):
            trace, _, offsets = protocol.plan(units, held, case, seed)
            if case == "stagger" and len(held) == 1:
                unit = units[held[0]]
                trace = unit[np.linspace(0, len(unit)-1, 25).round().astype(int)]
            origin = list(state.INITIAL)[(j+sum(held)) % len(state.INITIAL)]
            if origin not in trials:
                continue
            errors = rollout(*trials[origin], y, fit, audit, raw, trace.reshape(5, 5), offsets,
                             f"{key}-{j}-{origin}", split, book)
            traces.append(dict(id=key, held=held, seed=seed, split=split, case=case, origin=origin,
                               train=train["sha256"], accepted=list(trials), mse=errors))
    return list(finish(book, prior)), traces, original["sha256"]


def main():
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("data", "ab_labels", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--seed", type=int, default=2929)
    args = cli.parse_args()
    archive = ROOT/"dist"/(VERSION+".zip")
    source = digest(archive.read_bytes())
    if f"{source}  {archive.name}" not in (ROOT/"SHA256SUMS").read_text().splitlines():
        raise ValueError("unverified ZIP")
    with TemporaryDirectory() as folder:
        with ZipFile(archive) as z:
            z.extractall(folder)
        sys.path.insert(0, str(Path(folder)/"src"))
        rows = pinned_ab(args.ab_labels)
        c, traces, train_digest = generate(args.data, Path(folder), args.seed)
        rows.extend(c)
    if any(len(set(r[k] for r in rows)) != len(rows) for k in ("id", "prompt")):
        raise ValueError("duplicate rows")
    args.output.mkdir(parents=True, exist_ok=False)
    counts = Counter("-".join([r["split"], r["task"], r["obs"]["signal"], r["label"]]) for r in rows)
    audit = dict(policy=VERSION, archive=source, seed=args.seed, weights=WEIGHT,
                 cases=SCHEDULES, data=train_digest, ab_labels=AB, counts=counts)
    for key, name, items in (("sha256", "meta", rows), ("trace_sha256", "traces", traces)):
        payload = (json.dumps(items, ensure_ascii=False, allow_nan=False)+"\n").encode()
        (args.output/f"{name}.json").write_bytes(payload)
        audit[key] = digest(payload)
    (args.output/"audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(counts, ensure_ascii=False))


if __name__ == "__main__":
    main()
