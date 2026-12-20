"""Re-evaluate A/B decisions on the reduced v37 training splits.

Only train.jsonl and the prior split schedule are used. Historical rows
provide the draws, retry menus and repetition counts. All non-idle costs
are recomputed with the candidate ZIP. C contributes only its hold prompt.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

import bearing_oracle_v31 as oracle

ROOT = Path(__file__).resolve().parents[1]


def encode(row):
    import selector
    obs = selector.small(dict(row["obs"], lean=True))
    prompt = sha256(selector.dump(selector.transfer_messages(obs)).encode()).hexdigest()
    return dict(row, obs=obs, prompt=prompt)


def startup(task, parent, fit, audit, future, row):
    """Evaluate every legal action against the same parent before deployment."""
    import signals
    import drift
    gate = signals.measure(parent, audit)
    cls = task == "A"
    if cls:
        opts, obs = signals.menu(parent.meta, fit["sha256"], gate, [], 1)
    else:
        opts, obs = drift.menu(parent.meta, fit["sha256"], gate, [], 1, 0)
    opts["A8"] = None
    obs.update(choices=opts, word=True, compact=True, route=True, voluntary=True, robust=True)

    def loss(model, split):
        metrics = signals.measure(model, split)
        return 1.-metrics["macro_f1"] if cls else metrics["rmse"]

    before = loss(parent, future)
    effective = {}
    for choice, spec in opts.items():
        if spec is None:
            effective[choice] = before
            continue
        child = signals.fit(parent, fit, spec)
        score = signals.measure(child, audit)
        accepted = (score["macro_f1"] > gate["macro_f1"] if cls else score["rmse"] < gate["rmse"])
        eligible = accepted and signals.guard(gate, score)
        effective[choice] = loss(child, future) if eligible else before
    best = min(effective, key=effective.get)
    if effective[best] >= .99*before:
        best = "A8"
    elif cls and effective["A0"] <= 1.015*effective[best]+1.e-8:
        best = "A0"
    return encode(dict(id=row["id"], task=task, split=row["split"], obs=obs,
                       label=best, before=before, effective=effective,
                       parent=fit["sha256"], origin=row.get("origin", []),
                       sampling=fit["sampling"]))


def starts(cfg, rows, full, raw=None):
    import a_sample_v37 as a
    import b_sample_v37 as b
    from baselines.model import Model
    from evidence import TrainingSplit
    x, y = full["x"], full["y"]
    params = {k: cfg[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}
    pools = np.array_split(np.random.default_rng(731).permutation(len(y)), 5)
    for row in rows:
        task = row["task"]
        if task == "A":
            # Same disjoint A fold protocol as panel_v14.panel.
            i = int(row["id"].split("-")[1])
            assert (i < 16) == (row["split"] == "train")
            pool = np.concatenate(pools[:4]) if i < 16 else pools[-1]
            idx = np.random.default_rng(740+i).permutation(pool)
            cut = int(len(idx)*(.4+.08*(i%5)))
            src, hist, target = idx[:cut], idx[cut::2], idx[cut+1::2]
        else:
            cut, width, mode = row["origin"]
            idx = np.arange(cut)
            if mode == "forward":
                src, hist = idx[:-120], idx[-120:]
            elif mode == "same":
                hist = idx[::5]
                src = np.setdiff1d(idx, hist)
            else:
                raise ValueError("unknown B prefix")
            target = np.arange(cut, cut+width)
            if row["split"] == "train" and target[-1] >= len(y)-390:
                raise ValueError("B training draw overlaps withheld tail")
        assert not (set(src)&set(hist) or set(src)&set(target) or set(hist)&set(target))
        features = x[src, :len(full["paths"])]
        model = Model(cfg["task"], full["paths"], cfg["classes"], features, y[src], **params)
        model.meta["profile"] = task
        model.fit(features, y[src], cfg["epochs"])
        fit = TrainingSplit(x=x[src], y=y[src], sha256=sha256(x[src].tobytes()).hexdigest())
        if task == "A":
            keep = a._representatives(raw[src], y[src])
            fit.update(x=x[src[keep]], y=y[src[keep]],
                       sampling=dict(total=len(src), selected=len(keep)))
        else:
            fit = b.sample(fit)
        yield startup(task, model, fit, dict(x=x[hist], y=y[hist]),
                      dict(x=x[target], y=y[target]), row)


def updates(cfg, full, schedule):
    """Replay original blocks with each sampled B anchor and all update actions."""
    import b_sample_v37
    import signals
    from evidence import TrainingSplit
    data = x, y = full["x"], full["y"]
    oracle.PANEL.clear()
    oracle.TRACES.clear()
    for cut, width, split in sorted(schedule):
        if cut+5*width > len(y)-(390 if split == "train" else 0):
            raise ValueError("B rollout crosses split boundary")
        ids = np.arange(cut)
        base_val = ids[::5]
        src = np.setdiff1d(ids, base_val)
        model = oracle.build_parent(data, src, cfg, full["paths"])
        train = TrainingSplit(x=x[src], y=y[src], sha256=sha256(x[src].tobytes()).hexdigest())
        anchor = signals.fit(model, b_sample_v37.sample(train), signals.PLANS["B"]["A2"])
        blocks = np.arange(cut, cut+5*width).reshape(5, width)
        for off, gain in enumerate((1.4, .7, 1.4, .7, 1.4)):
            vx = x[base_val].copy()
            vx[:, [1, 3, 4, 5, 6]] *= gain
            vx[:, 8:] += 2*np.log(gain)
            audit = dict(x=vx, y=y[base_val])
            oracle.simulate(anchor, data, blocks, [blk[off::5] for blk in blocks],
                            audit, "A2", split, collect=True)
    return [encode(dict(r, before=r["effective"]["A8"])) for r in oracle.PANEL.values()]


def group(r):
    return r["split"], tuple(r["origin"]), tuple(r["obs"].get("failed", []))


def generate(args, stamp):
    import a_sample_v37 as a
    import ims
    import selector
    import decision
    from baselines.data import read_dataset, CW_SCHEMA
    prior = json.loads((args.previous/"audit.json").read_bytes())
    previous = (args.previous/"meta.json").read_bytes()
    if (decision.VERSION != "lora_ver37" or prior["policy"] != "lora_ver35"
            or sha256(previous).hexdigest() != prior["sha256"]):
        raise ValueError("invalid release or prior panel")
    old = [r for r in json.loads(previous)
           if r["task"] in ("A", "B") or r["obs"]["signal"] == "hold"]
    representatives = {r["prompt"]: r for r in old}
    labels = {}
    sources = {}
    for key in ("A", "B"):
        pool = [r for r in representatives.values() if r["task"] == key
                and r["obs"]["signal"] not in ("hold", "update")]
        root = args.data/key
        cfg = json.loads((root/"baselines/configs"/(key+".json")).read_bytes())
        path = root/"public/train.jsonl"
        entry = read_dataset(path, cfg["task"], cfg["classes"],
                             CW_SCHEMA if key == "A" else ims._SCHEMA, extend=True)
        sources[key] = entry["sha256"]
        waves = a._read(path, cfg["classes"])[2] if key == "A" else None
        for ref, row in zip(pool, starts(cfg, pool, entry, waves), strict=True):
            labels[ref["prompt"]] = row
    old_updates = [r for r in representatives.values() if r["task"] == "B"
                   and r["obs"]["signal"] == "update"]
    groups = defaultdict(list)
    schedule = {(*r["origin"][:2], r["split"]) for r in old_updates}
    for row in updates(cfg, entry, schedule):
        groups[group(row)].append(row)
    # Match the release size and retry menu, never the future risk or label.
    # A retry that no longer occurs on the new parent has no valid target.
    for ref in old_updates:
        candidates = groups[group(ref)]
        if candidates:
            labels[ref["prompt"]] = candidates.pop(0)
    picked = []
    for ref in old:
        if ref["obs"]["signal"] == "hold":
            picked.append(encode(ref))
        elif ref["prompt"] in labels:
            picked.append(dict(labels[ref["prompt"]], id=ref["id"]+"-v37"))
    train = [r for r in picked if r["split"] == "train"]
    dev = [r for r in picked if r["split"] == "dev"]
    assert len({r["id"] for r in picked}) == len(picked)
    assert not {r["prompt"] for r in train} & {r["prompt"] for r in dev}
    assert all(r["label"] in r["obs"]["choices"] and r["prompt"] == encode(r)["prompt"]
               for r in picked)
    data = (selector.dump(picked)+"\n").encode()
    audit = dict(policy=decision.VERSION, archive=stamp, prior=prior["sha256"],
                 sha256=sha256(data).hexdigest(), sources=sources,
                 train=len(train), dev=len(dev), omitted_draws=len(old)-len(picked),
                 distribution=Counter(r["task"] for r in train),
                 targets=Counter("-".join((r["task"], r["obs"]["signal"], r["label"])) for r in train))
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/"meta.json").write_bytes(data)
    (args.out/"audit.json").write_text(json.dumps(audit, indent=2, ensure_ascii=False)+"\n")
    (args.out/"ab_trace.json").write_text(selector.dump(oracle.TRACES))
    print(json.dumps(audit, ensure_ascii=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for k in ("data", "previous", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--archive", type=Path, default=ROOT/"dist/lora_ver37.zip")
    args = parser.parse_args()
    os.umask(0o077)
    stamp = sha256(args.archive.read_bytes()).hexdigest()
    with TemporaryDirectory() as folder:
        with ZipFile(args.archive) as z:
            z.extractall(folder)
        sys.path.insert(0, str(Path(folder)/"src"))
        generate(args, stamp)
