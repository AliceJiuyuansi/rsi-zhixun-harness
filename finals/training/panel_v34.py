"""Build v34 paired decisions from public training engines, never public validation.

Repeated splits are correlated. The dev engine is excluded as a target for
training the policy but can be a source in another fold. All trajectory and
outcome fields stay outside of the messages sent to the controller.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from baselines.data import read_dataset
from baselines.model import Model
import control_v34
import decision
import device_state as ds
import drift
from evidence import TrainingSplit
import selector
import signals

AB = "f9238a0608f5207fbd62220771a80d385f015ab679d82f7145016cc7a06af571"


def digest(body):
    return sha256(body).hexdigest()


def message(parent, train, metrics, refused=None):
    tried = [] if not refused else [dict(choice=refused[0], train=train["sha256"], steps=1, accepted=False)]
    modern = decision.VERSION in ("lora_ver36", "lora_ver37", "lora_ver38", "lora_ver39", "lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52")
    lean = modern or decision.VERSION == "lora_ver35"
    protocol = {"lora_ver35": 35, "lora_ver36": 36, "lora_ver37": 36, "lora_ver38": 38, "lora_ver39": 38, "lora_ver40": 38, "lora_ver41": 38, "lora_ver42": 38, "lora_ver43": 38, "lora_ver44": 38, "lora_ver45": 38, "lora_ver46": 38, "lora_ver47": 38, "lora_ver48": 38, "lora_ver49": 38, "lora_ver50": 38, "lora_ver51": 38, "lora_ver52": 38}
    choices, obs = drift.menu(parent.meta, train["sha256"], metrics, tried, 1,
                              int(train["new"].sum()), control=protocol.get(decision.VERSION, True))
    if lean:
        import control_v35
        fleet, state, check = control_v35.observe(parent, train, metrics)
        obs.update(lean=True)
    else:
        fleet = ds.evidence(parent, train)
        check = control_v34.audit(parent, train)
        state = control_v34.state(parent, train, metrics, fleet, check)
    obs.update(choices=choices, fleet=fleet, typed=True, clock=True, word=True, voluntary=True,
               robust=True, route=True, compact=True, control=state)
    if refused:
        key, review, after = refused
        gain = (metrics["rmse"]-after["rmse"])/max(metrics["rmse"], 1.e-9)
        obs["reject"] = control_v34.rejection(dict(review=review, gain=gain),
                                               "forward_hold" if review["validation"] else "drift_hold")
        delta = drift.retry_delta(metrics, after)
        if delta is not None:
            obs["rejected_delta"] = delta
    return selector.small(obs)


def example(name, obs, risk, split):
    loss = {k: float(risk[k]) for k in obs["choices"]}
    prompt = digest(selector.dump(selector.transfer_messages(obs)).encode())
    # Hold wins all ties with a rejected or unchanged prediction. Do not
    # encourage a no-op fitting path just because it is listed first.
    best = min(loss, key=lambda k: (round(loss[k], 8), k != "A8", k not in ("A11", "A9", "A10")))
    return dict(id=name, task="C", label=best, split=split, prompt=prompt,
                obs=obs, before=loss["A8"], effective=loss)


def trajectory(unit, rng, count):
    # Include contiguous, irregular and broad-life releases, always in order.
    for i in range(count):
        width = [25, len(unit), int(rng.integers(26, len(unit)))][i % 3]
        start = int(rng.integers(len(unit)-width+1))
        if i == 0:
            start = 0
        subset = np.sort(rng.choice(unit[start:start+width], 25, replace=False))
        if decision.VERSION in ("lora_ver36", "lora_ver37", "lora_ver38", "lora_ver39", "lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52"):
            # Cover random sparse, uniform and contiguous sampling, including
            # regular releases with a missing observation at either edge.
            if i % 4 == 1:
                subset = np.sort(rng.choice(unit, 25, replace=False))
            if i % 4 == 3:
                step = rng.integers(1, (len(unit)-1)//24+1)
                start = int(rng.integers(len(unit)-24*step))
                subset = unit[start+step*np.arange(25)]
            if i % 4 in (1, 3):
                yield subset.reshape(5, 5), np.full(4, (i//4 % 2)*4, dtype=int)
                continue
        yield subset.reshape(5, 5), rng.integers(0, 5, size=4)


def forward(parent, xfit, xserve, y, raw, fit, audit, blocks, offsets, name, split, index):
    rows, trace = [], []
    ti, vi = list(fit), list(audit)
    consumed = len(ti)
    for j, block in enumerate(blocks[:-1]):
        ti.extend(np.delete(block, offsets[j]))
        vi.append(block[offsets[j]])
        train = TrainingSplit(x=xfit[ti], y=y[ti], projected=True, new=np.arange(len(ti)) >= consumed,
                              sha256="sha256:"+digest(b"".join(raw[i] for i in ti)))
        val = dict(x=xserve[vi], y=y[vi], projected=True, new=np.arange(len(vi)) == len(vi)-1)
        before = drift.measure(parent, val)
        obs = message(parent, train, before)
        deployed, rejected = {"A8": parent}, []
        if decision.VERSION in ("lora_ver36", "lora_ver37", "lora_ver38", "lora_ver39", "lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52"):
            options = {k: v for k, v in obs["choices"].items() if v is not None}
        else:
            options = ds.ADAPT
        for key, spec in options.items():
            child = ds.fit(parent, train, spec)
            after, review = drift.select_update("C", parent, child, train, before, val)
            ok = review["validation"] and review["passed"]
            deployed[key] = child if ok else parent
            if not ok:
                rejected.append((key, review, after))
        horizon = blocks[j+1:]
        risk, errors = {}, {}
        for key, model in deployed.items():
            pred = ds.predict(model.meta["signal_v5"], xserve[horizon.ravel()])
            mse = np.mean((pred.reshape(horizon.shape)-y[horizon])**2, axis=1)
            errors[key] = mse.tolist()
            if decision.VERSION in ("lora_ver38", "lora_ver39", "lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52") and "A14" in obs["choices"]:
                # A transient readout expires at the next durable update.
                # Its counterfactual is scored on the next window only.
                risk[key] = np.sqrt(mse[0])
            else:
                risk[key] = np.sqrt(.85*np.average(mse, weights=.37**np.arange(len(mse)))+.15*mse.max())
        ident = f"{name}-{j}"
        rows.append(example(ident, obs, risk, split))
        if rejected:
            trial = rejected[(index+j) % len(rejected)]
            rows.append(example(ident+"-retry", message(parent, train, before, trial), risk, split))
        # Roll the precommitted policy, independent of future loss.
        key = list(options)[(index+5*j) % len(options)]
        trace.append(dict(id=ident, train=train["sha256"], mse=errors, factual=key,
                          rejected=[r[0] for r in rejected]))
        if deployed[key] is not parent:
            parent = deployed[key]
            # A temporary-only readout does not consume the labels that
            # still need to enter the permanent posterior on a later fit.
            if decision.VERSION not in ("lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52") or "posterior" in parent.meta["signal_v5"]:
                consumed = len(ti)
    return rows, trace


def fold(job):
    data, index, device, seed, draws = job
    rng = np.random.default_rng([seed, device, index])
    cfg = json.loads((data/"C/baselines/configs/C.json").read_bytes())
    path = data/"C/public/train.jsonl"
    raw = path.read_bytes().splitlines(keepends=True)
    full = read_dataset(path, "regression", [], extend=True)
    x, y = full["x"], full["y"]
    units = ds.sections(y)
    if len(units) != 4 or x.shape != (len(raw), 257):
        raise ValueError("expected four public v4 training engines")
    # v35/36 reserve a development engine. v37 holds out the target
    # in every fold, retaining all other sources for the three-source gate.
    sources = [u for i, u in enumerate(units) if device != i and
               (decision.VERSION not in ("lora_ver35", "lora_ver36") or i != 3)]
    rate = (.08, .12, .16, .2)[index % 4]
    audit = np.sort(np.concatenate([rng.choice(u[1:-1], int(rate*len(u)), replace=False) for u in sources]))
    fit = np.setdiff1d(np.concatenate(sources), audit)
    unit = units[device]
    assert not set(unit).intersection(fit) and not set(unit).intersection(audit)
    with TemporaryDirectory() as temp:
        file = Path(temp)/"train.jsonl"
        file.write_bytes(b"".join(raw[i] for i in fit))
        stats = {}
        t = TrainingSplit(read_dataset(file, "regression", [], extend=True, stats=stats), condition=stats,
                          new=np.ones(len(fit), dtype=bool))
        file = Path(temp)/"audit.jsonl"
        file.write_bytes(b"".join(raw[i] for i in audit))
        val = read_dataset(file, "regression", [], extend=True)
    settings = {k: cfg[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}
    base = Model("regression", full["paths"], [], x[fit, :18], y[fit], **settings)
    base.meta["profile"] = "C"
    base.fit(x[fit, :18], y[fit], cfg["epochs"])
    split = "dev" if device == 3 else "train"
    name = f"c-{device}-{index}"
    before = signals.measure(base, val)
    obs = message(base, t, before)
    schedule = list(trajectory(unit, rng, draws))
    starts = np.array([a[0] for a, _ in schedule]+[unit[:5], unit[np.linspace(0, len(unit)-1, 25).round().astype(int)[:5]]])
    pred = base.predict(x[starts.ravel(), :18]).reshape(starts.shape)
    cold = {"A8": float(np.mean((pred-y[starts])**2))}
    models = {}
    menu = ds.COLD35 if decision.VERSION == "lora_ver35" else ds.COLD
    if decision.VERSION in ("lora_ver36", "lora_ver37", "lora_ver38", "lora_ver39", "lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52"):
        menu = ds.menu38(None, 0) if decision.VERSION in ("lora_ver38", "lora_ver39", "lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52") else ds.menu36(None, 0)
    for key, spec in menu.items():
        child = ds.fit(base, t, spec)
        if decision.VERSION in ("lora_ver39", "lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52"):
            from censor_v39 import select
            projected = dict(val, x=drift.project(child, val["x"], serving=True),
                             new=np.zeros(len(val["y"]), dtype=bool), projected=True)
            measured = select(child, projected, before)
        else:
            measured = signals.measure(child, val)
        if measured["rmse"] >= before["rmse"] or not signals.guard(before, measured):
            cold[key] = cold["A8"]
            continue
        pf, ps = drift.project(child, x), drift.project(child, x, serving=True)
        models[key] = child, pf, ps
        pred = ds.predict(child.meta["signal_v5"], ps[starts.ravel()]).reshape(starts.shape)
        cold[key] = float(np.mean((pred-y[starts])**2))
    rows = [example(name+"-init", obs, {k: np.sqrt(v) for k, v in cold.items()}, split)]
    history = [dict(id=name, held=device, train=t["sha256"], cold=cold, accepted=list(models))]
    for s, (blocks, offsets) in enumerate(schedule):
        if not models:
            break
        key = list(models)[(index+s) % len(models)]
        series, trace = forward(*models[key], y, raw, fit, audit, blocks, offsets,
                                f"{name}-{s}-{key}", split, s+index)
        rows.extend(series)
        history.extend(trace)
    return rows, history

def make(args):
    if decision.VERSION != "lora_ver34" or digest(args.previous.read_bytes()) != AB:
        raise ValueError("incompatible controller or A/B lineage")
    args.out.mkdir(parents=True, exist_ok=False)
    jobs = [(args.data, i, d, args.seed, args.draws) for i in range(args.folds) for d in range(4)]
    pool, traces = {}, []
    with ProcessPoolExecutor(args.workers) as proc:
        for i, (rows, history) in enumerate(proc.map(fold, jobs)):
            traces.extend(history)
            for row in rows:
                same = pool.setdefault(row["prompt"], row)
                if (same["split"], same["effective"]) != (row["split"], row["effective"]):
                    raise ValueError("same observable state, conflicting split or risk")
            if i % 4 == 3:
                print(i+1, len(pool), flush=True)
    hold = dict(task="C", signal="hold", clock=True, typed=True, word=True, choices={"A8": None})
    idle = example("c-idle", hold, {"A8": 0.}, "train")
    pool[idle["prompt"]] = idle
    (args.out/"book.json").write_text(selector.dump(list(pool.values())))
    (args.out/"trajectory.json").write_text(selector.dump(traces))
    rng = random.Random(args.seed)
    items = list(pool.values())
    rng.shuffle(items)
    picked = []
    for split in ("train", "dev"):
        quota = args.size if split == "train" else 128
        rows = [r for r in items if r["split"] == split]
        seeds = [r for r in rows if r["obs"]["signal"] != "update"]
        updates = [r for r in rows if r["obs"]["signal"] == "update"]
        retry = [r for r in updates if r["obs"].get("failed")][:quota//5]
        direct = [r for r in updates if not r["obs"].get("failed")]
        picked += seeds+retry+direct[:max(0, quota-len(seeds)-len(retry))]
    ab = [r for r in json.loads(args.previous.read_bytes()) if r["task"] in ("A", "B")]
    picked.extend(ab)
    # Preserve A/B behaviour and keep first-decision prompts represented
    # despite there being four updates per trajectory and multiple schedules.
    for subset, repeats in ((ab, args.ab_repeats), (items, args.init_repeats)):
        for r in subset:
            if r["split"] == "train" and (r["task"] != "C" or r["obs"]["signal"] != "update"):
                picked.extend(dict(r, id=r["id"]+f"-r{i}") for i in range(1, repeats))
    assert len({r["id"] for r in picked}) == len(picked)
    prompts = {s: {r["prompt"] for r in picked if r["split"] == s} for s in ("train", "dev")}
    assert not prompts["train"].intersection(prompts["dev"])
    body = (selector.dump(picked)+"\n").encode()
    (args.out/"meta.json").write_bytes(body)
    meta = dict(policy=decision.VERSION, sha256=digest(body), archive=digest((ROOT/"dist/lora_ver34.zip").read_bytes()),
                prior_ab=AB, seed=args.seed, draws=args.draws, folds=args.folds, states=len(pool),
                unique={s: len(x) for s, x in prompts.items()}, ab_repeats=args.ab_repeats,
                init_repeats=args.init_repeats, update_states=len(traces)-len(jobs),
                distribution=Counter(f"{r['split']}-{r['task']}" for r in picked),
                targets=Counter(f"{r['obs']['signal']}-{r['label']}" for r in picked
                                if r["task"] == "C" and r["split"] == "train"))
    (args.out/"audit.json").write_text(json.dumps(meta, indent=2)+"\n")
    print(selector.dump(meta))


if __name__ == "__main__":
    os.umask(0o077)
    p = ArgumentParser()
    for key in ("data", "previous", "out"):
        p.add_argument(key, type=Path)
    for key, default in dict(seed=340017, workers=10, draws=16, folds=20, size=3400,
                             ab_repeats=16, init_repeats=6).items():
        p.add_argument("--"+key.replace("_", "-"), type=int, default=default)
    make(p.parse_args())
