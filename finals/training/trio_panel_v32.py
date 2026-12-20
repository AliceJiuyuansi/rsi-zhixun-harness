"""Cross-fit ver32 C cold and continuation decisions using the training split only.

The legacy A/B examples retain their labels, state, order and (at 129 C draws)
positions. C prompts contain no access to future labels, held engine indices or
schedule names. Only the offline supervision builder sees future errors.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

import robust_v21 as protocol
from trio_panel_v29 import ROOT, add
from trio_panel_v30 import SCHEDULES, MARGIN, RISK, finalize, regret_loss
from trio_panel_v31 import digest, load, payload, validate

VERSION = "lora_ver32"
RANDOM_REPEATS = 8
PRIOR = "d65796ea5ceb932213c96fe4fc8c8afbc1706257d24740d6c38d8f16217c86c7"


def updates(model, x, y, fit, audit, raw, blocks, offsets, name, split, book, preferred):
    import drift
    import device_state as state
    from evidence import TrainingSplit

    train_ids, checks, history = list(fit), list(audit), []
    consumed = len(train_ids)
    for j, block in enumerate(blocks[:-1]):
        train_ids.extend(np.delete(block, offsets[j]))
        checks.append(block[offsets[j]])
        train = TrainingSplit(x=x[train_ids], y=y[train_ids], projected=True,
                              sha256=sha(b"".join(raw[i] for i in train_ids)),
                              new=np.arange(len(train_ids)) >= consumed)
        val = dict(x=x[checks], y=y[checks], projected=True, new=np.arange(len(checks)) == len(checks)-1)
        before = drift.measure(model, val)
        menu = drift.updates("C", model.meta["signal_v5"], int(train["new"].sum()))
        fleet = state.evidence(model, train)
        # The accepted readout may differ from the freshly fitted child.
        deployed = {"A8": model}
        for k, spec in menu.items():
            child = state.fit(model, train, spec)
            _, review = drift.select_update("C", model, child, train, before, val)
            deployed[k] = child if review["passed"] and review.get("validation", True) else model
        horizon = blocks[j+1:]
        mse = {}
        for k, candidate in deployed.items():
            pred = state.predict(candidate.meta["signal_v5"], x[horizon.ravel()])
            mse[k] = ((pred.reshape(horizon.shape)-y[horizon])**2).mean(axis=1)
        risk = regret_loss(mse, .5**np.arange(len(horizon)))
        rejected = [k for k in menu if deployed[k] is model]
        for failed in [None, *rejected]:
            add(book, f"{name}-{j}-{failed}", split, "update", menu, fleet, risk, failed)
        # Advance the prespecified trajectory, never the hindsight winner.
        factual = preferred if preferred in menu else "A7"
        history.append(dict(train=train["sha256"], rejected=rejected, factual=factual,
                            mse={k: v.tolist() for k, v in mse.items()}))
        if deployed[factual] is not model:
            consumed = len(train_ids)
            model = deployed[factual]
    return history


def sha(data):
    from hashlib import sha256
    return "sha256:"+sha256(data).hexdigest()


def generate(data, tmp, seed, draws):
    import decision
    import drift
    import device_state as state
    import signals
    from baselines.data import read_dataset
    from baselines.model import Model
    from evidence import TrainingSplit

    if decision.VERSION != VERSION or not {"A1", "A6"} <= state.INITIAL.keys():
        raise ValueError("wrong release or missing cold control")
    path = data/"C/public/train.jsonl"
    raw = path.read_bytes().splitlines(keepends=True)
    source = read_dataset(path, "regression", [], extend=True)
    x, y = source["x"], source["y"]
    units = state.sections(y)
    if len(units) != 4 or min(map(len, units)) < 50 or len(y) != len(raw):
        raise ValueError("expected four v4 C training devices")
    cfg = load(data/"C/baselines/configs/C.json")
    settings = {k: cfg[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}
    files = SimpleNamespace(train_path=tmp/"fit.jsonl", validation_path=tmp/"audit.jsonl")
    width = len(source["paths"])

    def starter(fit):
        base = Model("regression", source["paths"], [], x[fit, :width], y[fit], **settings)
        base.meta["profile"] = "C"
        base.fit(x[fit, :width], y[fit], cfg["epochs"])
        return base

    def training(file):
        stats = {}
        return TrainingSplit(read_dataset(file, "regression", [], extend=True, stats=stats), condition=stats)

    book, traces, cold = {}, [], []
    add(book, "c-hold", "train", "hold", {}, [], {"A8": 0.})
    protocol.CASES = SCHEDULES
    for device, unit in enumerate(units):
        fit = np.concatenate([g for i, g in enumerate(units) if i != device])
        files.train_path.write_bytes(b"".join(raw[i] for i in fit))
        train = training(files.train_path)
        base = starter(fit)
        choices, _ = drift.menu(base.meta, train["sha256"], {"rmse": 0.}, [], 1, 0)
        if list(choices) != [*state.INITIAL, "A8"]:
            raise ValueError("initial menu mismatch")
        # No target labels affect the query. Pair the immediate next five
        # flights across continuous, sparse and random starts on this engine.
        sparse = unit[np.linspace(0, len(unit)-1, 25).round().astype(int)]
        random = [protocol.plan(units, (device,), k, seed+i)[0][:5] for i in range(RANDOM_REPEATS)
                  for k in ("block_0", "block_1", "block_2")]
        starts = (0, (len(unit)-25)//2, len(unit)-25)
        anchors = [unit[i:i+5] for i in starts]
        contiguous = np.lib.stride_tricks.sliding_window_view(unit, 5)
        cases = np.array([*anchors, sparse[:5], *random, *contiguous])
        idx = np.searchsorted(unit, cases)
        pred = {k: state.fit(base, train, spec).predict(x[unit]) for k, spec in state.INITIAL.items()}
        pred["A8"] = base.predict(x[unit, :width])
        losses = {k: ((v[idx]-y[cases])**2).mean(axis=1) for k, v in pred.items()}
        # Give equal weight to the three anchor starts together, sparse,
        # random, and all contiguous five-flight windows. Overlapping windows
        # are repeated measures within an engine, never additional engines.
        end = 4+len(random)
        mse = {k: float((v[:3].mean()+v[3]+v[4:end].mean()+v[end:].mean())/4) for k, v in losses.items()}
        cold.append(mse)
        traces.append(dict(id=f"init-{device}", train=train["sha256"], held=[device],
                           windows={k: v.tolist() for k, v in losses.items()}, mse=mse))
        fleet = state.evidence(base, train)
        for failed in [None, *state.INITIAL]:
            add(book, f"init-{device}-{failed}", "train", "init", state.INITIAL, fleet, mse, failed)
    prior = {k: float(np.mean([m[k] for m in cold])) for k in cold[0]}
    full = starter(np.arange(len(y)))
    fleet = state.evidence(full, training(path))
    for failed in [None, *state.INITIAL]:
        add(book, f"full-init-{failed}", "train", "init", state.INITIAL, fleet, prior, failed)

    for held in protocol.FOLDS:
        split = "dev" if 3 in held else "train"
        fit, audit = protocol.inner_split(units, held, seed)
        files.train_path.write_bytes(b"".join(raw[i] for i in fit))
        files.validation_path.write_bytes(b"".join(raw[i] for i in audit))
        base = starter(fit)
        train, val = drift.splits(base, files, tmp)
        score = signals.measure(base, val)
        trials = {}
        for k in ("A1", "A6"):
            child = state.fit(base, train, state.INITIAL[k])
            check = signals.measure(child, val)
            if check["rmse"] < score["rmse"] and signals.guard(score, check):
                trials[k] = child, drift.project(child, x)
        for rep in range(draws if split == "train" else 1):
            for j, case in enumerate(SCHEDULES):
                trace, _, offsets = protocol.plan(units, held, case, seed+rep)
                if case == "stagger" and len(held) == 1:
                    unit = units[held[0]]
                    trace = unit[np.linspace(0, len(unit)-1, 25).round().astype(int)]
                # Cover both the new readout and the incumbent. Across repeats
                # vary the updating path as well as the source engine.
                origin, preferred = (("A1", "A1"), ("A1", "A7"), ("A6", "A7"))[(j+rep) % 3]
                if origin not in trials:
                    continue
                uid = f"c-{''.join(map(str, held))}-{rep}-{j}-{origin}"
                history = updates(*trials[origin], y, fit, audit, raw, trace.reshape(5, 5),
                                  offsets, uid, split, book, preferred)
                traces.append(dict(id=uid, held=held, seed=seed+rep, split=split, case=case,
                                   origin=origin, train=train["sha256"], history=history))
    return list(finalize(book, prior)), traces, source["sha256"]


def select(rows, draws, share):
    """Stratify by the actual winner, retry and held source. Never promote a loser."""
    fixed, pools = [], defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["split"] != "train":
            continue
        obs = r["obs"]
        if obs["signal"] != "update":
            fixed.append(r)
            continue
        k, values = r["label"], r["effective"]
        runner = min((v for j, v in values.items() if j != k), default=values[k])
        margin = (runner-values[k])/max(runner, 1.e-8)
        if margin <= 1.e-6:
            continue
        pools[(k, bool(obs.get("failed")))][r["id"].split("-")[1]].append((-margin, r["id"], r))
    weights = {"A1": share, "A7": 1.-share, "A0": .16, "A8": .16}
    ranked = []
    for (label, retry), by_source in pools.items():
        priority = weights[label]*(.15 if retry else 1.)
        bucket = sorted((i, *record) for group in by_source.values()
                        for i, record in enumerate(sorted(group, key=lambda z: z[:2])))
        ranked.extend(((i+.5)/priority, key) for i, (_, _, key, _) in enumerate(bucket))
    count = draws-len(fixed)
    if not 0 < count <= len(ranked):
        raise ValueError(f"need {count} informative updates, found {len(ranked)}")
    kept = {r["id"] for r in fixed} | {key for _, key in sorted(ranked)[:count]}
    return [r for r in rows if r["id"] in kept or r["split"] == "dev"]


def build(args):
    prior = load(args.prior/"audit.json")
    if (prior["policy"] != "lora_ver31" or prior["sha256"] != PRIOR
            or prior["sha256"] != digest(args.prior/"meta.json")
            or prior["trace_sha256"] != digest(args.prior/"traces.json")
            or prior["archive"] != digest(ROOT/"dist/lora_ver31.zip")):
        raise ValueError("require the released ver31 training panel")
    zpath = ROOT/"dist"/(VERSION+".zip")
    archive = digest(zpath)
    if f"{archive}  {zpath.name}" not in (ROOT/"SHA256SUMS").read_text().splitlines():
        raise ValueError("unverified release ZIP")
    oracle = load(args.oracle)
    if (oracle["archive"] != archive or oracle["source"].removeprefix("sha256:") !=
            prior["data"].removeprefix("sha256:")):
        raise ValueError("C oracle provenance mismatch")
    source = load(args.prior/"meta.json")
    with TemporaryDirectory() as folder:
        with ZipFile(zpath) as z:
            for k in ("src/selector.py", "src/baselines/data.py"):
                if z.read(k) != (ROOT/k).read_bytes():
                    raise ValueError("different selector or parser in sampler checkout")
            z.extractall(folder)
        sys.path.insert(0, str(Path(folder)/"src"))
        import selector
        c, history, data = generate(args.data, Path(folder), args.seed, args.draws)
        if data != prior["data"]:
            raise ValueError("C training source changed")
        selected = select(c, args.c_draws, args.carry_share)
        if not any(r["label"] == "A1" and r["split"] == "train" for r in selected):
            raise ValueError("no paired improvement from the new action")
        # Keep all inherited A/B positions with the default 129 C examples.
        remaining = iter(r for r in selected if r["split"] == "train")
        rows = []
        for r in source:
            if r["task"] != "C":
                rows.append(r)
            elif r["split"] == "train":
                replacement = next(remaining, None)
                if replacement:
                    rows.append(replacement)
        rows.extend(remaining)
        rows.extend(r for r in selected if r["split"] == "dev")
        for r in rows:
            validate(selector, r)
    if len(set(r["id"] for r in rows)) != len(rows) or any(
            {r["prompt"] for r in rows if r["task"] == task and r["split"] == "train"} &
            {r["prompt"] for r in rows if r["task"] == task and r["split"] == "dev"}
            for task in ("B", "C")):
        raise ValueError("duplicate IDs or overlapping B/C train and dev prompts")
    counts = Counter("-".join([r["split"], r["task"], r["obs"]["signal"], r["label"]]) for r in rows)
    traces = dict(prior=PRIOR, oracle=digest(args.oracle), cases=SCHEDULES, history=history,
                  random_repeats=RANDOM_REPEATS, seed=args.seed, draws=args.draws, c_draws=args.c_draws, carry_share=args.carry_share,
                  margin=MARGIN, risk=RISK, c_ids=[r["id"] for r in selected if r["split"] == "train"])
    args.output.mkdir(parents=True, exist_ok=False)
    audit = dict(policy=VERSION, archive=archive, data=data, counts=counts)
    for name, key, value in (("meta", "sha256", rows), ("traces", "trace_sha256", traces)):
        file = args.output/(name+".json")
        file.write_bytes(payload(value))
        audit[key] = digest(file)
    (args.output/"audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2)+"\n")
    full, = [r for r in rows if r["id"] == "full-init-None"]
    print(json.dumps(dict(counts=counts, full=full["label"], cold=full["effective"],
                          train=sum(r["split"] == "train" for r in rows),
                          dev=sum(r["split"] == "dev" for r in rows)), ensure_ascii=False))


if __name__ == "__main__":
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for key in ("data", "prior", "oracle", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--seed", type=int, default=3030)
    cli.add_argument("--draws", type=int, default=3, help="training draws per schedule")
    cli.add_argument("--c-draws", type=int, default=129)
    cli.add_argument("--carry-share", type=float, default=.60, help="relative quota vs joint on decisive states")
    args = cli.parse_args()
    if args.draws < 1 or not 0 < args.carry_share < 1:
        cli.error("expected positive draws and a fraction in (0,1)")
    build(args)
