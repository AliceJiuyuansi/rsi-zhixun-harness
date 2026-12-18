"""Build ABC labels from train.jsonl only. No validation or contest records are inputs."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def emit(obs, ident, split, before, effective, details, anchor=None):
    if args.v16:
        obs = dict(obs, compact=True, voluntary=True)
        if args.v19:
            obs["route"] = True
        if args.v17:
            obs["word"] = True
        obs["choices"].setdefault("A8", None)
        effective.setdefault("A8", before)
    obs = selector.small(obs)
    prompt = sha256(selector.dump(selector.transfer_messages(obs)).encode()).hexdigest()
    if prompt in seen:
        return
    seen.add(prompt)
    best = min(effective.values())
    key = min(effective, key=effective.get)
    # Stable tie breaking. Prefer proven settings when effectively equivalent.
    tolerance = 1.05 if args.v20 and obs["task"] == "C" and obs["signal"] == "init" else 1.015
    if anchor in effective and effective[anchor] <= best*tolerance + 1.e-8:
        key = anchor
    elif "A8" in effective and effective["A8"] <= best*1.01 + 1.e-8:
        key = "A8"
    if args.v16 and obs["signal"] == "update":
        # Prefer an established action within noise. Teach hold if it is
        # materially safer, including after an expensive failed attempt.
        if anchor is not None and effective[anchor] <= best*1.08+1.e-8:
            key = anchor
        elif before <= best*1.025+1.e-8:
            key = "A8"
    history = dict(id=ident, task=obs["task"], split=split, prompt=prompt, obs=obs,
                   before=before, effective=effective, label=key, margin=max(effective.values())-best)
    print(selector.dump(dict(history, trials=details)), file=log)
    if split == "train" and obs["signal"] == "update" and "failed" not in obs:
        if (not args.v16 and best >= before*.996) or history["margin"] <= .015*max(before, 1.e-6):
            return
    samples.append(history)


def panel(task, tmp):
    path = args.data/task/"public/train.jsonl"
    cfg = json.loads((args.data/task/"baselines/configs"/(task+".json")).read_bytes())
    raw = path.read_bytes().splitlines(keepends=True)
    source = read_dataset(path, cfg["task"], cfg["classes"], extend=True)
    x, y = source["x"], source["y"]
    width = len(source["paths"])
    settings = {k: cfg[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}

    def start(fit, hist, future, ident, split):
        assert not (set(fit)&set(hist) or set(fit)&set(future) or set(hist)&set(future))
        parent = Model(cfg["task"], source["paths"], cfg["classes"], x[fit, :width], y[fit], **settings)
        parent.meta["profile"] = task
        parent.fit(x[fit, :width], y[fit], cfg["epochs"])
        digest = sha256(x[fit].tobytes()).hexdigest()
        train = TrainingSplit(x=x[fit], y=y[fit], sha256=digest)
        if task == "C":
            files = SimpleNamespace(train_path=tmp/"fit", validation_path=tmp/"audit")
            for p, ids in [(files.train_path, fit), (files.validation_path, hist)]:
                p.write_bytes(b"".join(raw[j] for j in ids))
            train, _ = drift.splits(parent, files, tmp)
        val = dict(x=x[hist], y=y[hist])
        test = dict(x=x[future], y=y[future])
        before = signals.measure(parent, val)
        if task == "A":
            opts, obs = signals.menu(parent.meta, digest, before, [], 1)
            def loss(model):
                return 1-signals.measure(model, test)["macro_f1"]
        else:
            opts, obs = drift.menu(parent.meta, digest, before, [], 1, 0)
            def loss(model):
                return signals.measure(model, test)["rmse"]
        if args.v18 and task == "C":
            import fleet
            obs["fleet"] = fleet.evidence(parent, train)
        cost = loss(parent)
        details, effective, models = {}, {}, {}
        for k, spec in opts.items():
            if spec is None:
                effective[k] = cost
                continue
            candidate = signals.fit(parent, train, spec)
            models[k] = candidate
            m = signals.measure(candidate, val)
            better = m["macro_f1"] > before["macro_f1"] if task == "A" else m["rmse"] < before["rmse"]
            ok = better and signals.guard(before, m)
            value = loss(candidate)
            details[k] = dict(accepted=ok, loss=value)
            effective[k] = value if ok else cost
        normal = {"A":"A0", "B":"A2", "C":"A7"}[task]
        emit(obs, ident, split, cost, effective, details, normal)
        return models[normal]

    def sequence(parent, hist, indices, size, ident, split, phase):
        assert not np.intersect1d(hist, indices).size
        features = drift.project(parent, x[indices])
        xv, yv = drift.project(parent, x[hist]), y[hist]
        for j in range(min(4, len(indices)//size-1)):
            block = np.arange(j*size, (j+1)*size)
            audit = block[phase::5]
            add = np.setdiff1d(block, audit)
            future = block+size
            if args.horizon and j+3 <= len(indices)//size:
                # Cost of keeping this candidate through a missed update.
                future = np.r_[future, future+size]
            digest = sha256(x[indices[add]].tobytes()).hexdigest()
            t = TrainingSplit(projected=True, new=np.ones(len(add), bool), sha256=digest,
                              x=features[add], y=y[indices[add]])
            mask = np.r_[np.zeros(len(yv), bool), np.ones(len(audit), bool)]
            xv, yv = np.vstack((xv, features[audit])), np.r_[yv, y[indices[audit]]]
            val = dict(projected=True, x=xv, y=yv, new=mask)
            before = signals.measure(parent, val)
            head = parent.meta["signal_v5"]
            opts, obs = drift.menu(parent.meta, digest, before, [], 3+2*j, len(add))
            if args.v16:
                from forward_gate import forecast
                obs["outlook"] = round(forecast(task, head, t)["forward"], 2)
            if args.v18 and task == "C":
                import fleet
                obs["fleet"] = fleet.evidence(parent, t)
            summary = adaptation.summary(head, t)
            obs["train_error"] = [summary["residual"], summary["over"]]
            if task == "C":
                obs.update(cohort=adaptation.describe(summary), parent_error=list(adaptation.current_error(head, t)))

            def loss(candidate):
                diff = drift.corrected(candidate.meta, features[future])-y[indices[future]]
                mse = np.mean(diff**2)
                if args.v20 and task == "C" and j+3 <= len(indices)//size:
                    # An unrefreshed candidate can live through a missed release.
                    # Never pass the next two training windows into fit or review.
                    later = future+size
                    err = drift.corrected(candidate.meta, features[later])-y[indices[later]]
                    mse = .65*mse+.35*np.mean(err**2)
                return float(np.sqrt(mse))
            cost = loss(parent)
            effective, details, trials = {}, {}, {}
            for k, spec in opts.items():
                if spec is None:
                    effective[k] = cost
                    continue
                child = signals.fit(parent, t, spec)
                if args.v16:
                    m, verdict = drift.select_update(task, parent, child, t, before, val)
                    ok = verdict["passed"]
                else:
                    m = signals.measure(child, val)
                    ok = drift.accept(task, before, m)
                value = loss(child)
                effective[k] = value if ok else cost
                details[k] = dict(accepted=ok, loss=value, delta=drift.retry_delta(before, m))
                trials[k] = child
            key = "A7" if task == "C" else "A2"
            emit(obs, ident+f"-{j}", split, cost, effective, details, key)
            if not details[key]["accepted"]:
                remaining = {k: v for k, v in opts.items() if k != key}
                remaining["A8"] = None
                retry = dict(obs, choices=remaining, failed=[key], rejected_delta=details[key]["delta"])
                retry_cost = {k: effective.get(k, cost) for k in remaining}
                emit(retry, ident+f"-{j}-retry", split, cost, retry_cost, details)
            else:
                parent = trials[key]  # fixed behavior policy independent of future scores

    if task == "A":
        pools = np.array_split(np.random.default_rng(731).permutation(len(y)), 5)
        for i in range(20):
            split = "train" if i < 16 else "dev"
            ids = np.random.default_rng(740+i).permutation(np.concatenate(pools[:4]) if i < 16 else pools[-1])
            cut = int(len(ids)*(.4+.08*(i%5)))
            start(ids[:cut], ids[cut::2], ids[cut+1::2], f"A-{i}", split)
    if task == "B":
        for cut in [*range(420, 1400, 55), len(y)-390]:
            split = "dev" if cut == len(y)-390 else "train"
            end = len(y) if split == "dev" else len(y)-390
            hist = np.arange(0, cut, 6)
            fit = np.setdiff1d(np.arange(cut), hist)
            parent = start(fit, hist, np.arange(cut, cut+78), f"B-{cut}", split)
            for size in (39, 78, 60):
                seq = np.arange(cut, min(cut+5*size, end))
                sequence(parent, hist, seq, size, f"B-{cut}-{size}", split, cut%5)
        if args.forward or args.v16:
            # A contiguous future history simulates arrival in a new regime.
            # Stop before the final 390 rows reserved for evaluation.
            for cut in range(320, 1201, 55):
                hist = np.arange(cut, cut+120)
                fit = np.arange(cut)
                parent = start(fit, hist, np.arange(cut+120, cut+198), f"BF-{cut}", "train")
                for size in (39, 60, 78):
                    indices = np.arange(cut+120, min(cut+120+5*size, len(y)-390))
                    sequence(parent, hist, indices, size, f"BF-{cut}-{size}", "train", cut%5)
    if task == "C":
        units = np.split(np.arange(len(y)), np.flatnonzero(np.diff(y)>0)+1)
        if len(units) != 4:
            raise ValueError("expected four training trajectories")
        for i, unit in enumerate(units):
            split = "dev" if i == 3 else "train"
            if args.horizon and split == "dev":
                continue
            pool = np.concatenate([a for j,a in enumerate(units[:3]) if j != i])
            if args.horizon:
                # Vary how much of the past cohort the gate sees. No development
                # device, validation file or official results enter these trials.
                for pos in range(12):
                    hist = pool[pos::12] if pos < 6 else pool[(pos-6)*10:(pos-6)*10+18]
                    fit = np.setdiff1d(pool, hist)
                    parent = start(fit, hist, unit[:12], f"CH-{i}-{pos}", split)
                    for size in (5, 9, 12, 13, 15):
                        for frac in (0., .15, .3):
                            seq = unit[round(frac*len(unit)):]
                            rng = np.random.default_rng(421+pos+13*i+size)
                            seq = np.array([rng.choice(a) for a in np.array_split(seq, min(len(seq), 5*size))])
                            sequence(parent, hist, seq, size, f"CH-{i}-{pos}-{size}-{frac}", split, pos%5)
                continue
            for offset in range(10 if args.v19 and split == "train" else 4):
                hist = pool[offset::(6 if offset < 4 else 11)]
                fit = np.setdiff1d(pool, hist)
                future = unit[:12]
                if args.v19:
                    # Test the selected readout under different lifetimes at arrival.
                    future = np.concatenate([part[:max(1, len(part)//5)]
                                             for part in (unit, unit[len(unit)//4:], unit[len(unit)//3:])])
                parent = start(fit, hist, future, f"C-{i}-{offset}", split)
                if args.v19 and offset >= 4:
                    continue
                for frac in (0., .12, .24, .36):
                    sub = unit[round(frac*len(unit)):]
                    for size in (5, 8):
                        rng = np.random.default_rng(817+offset+11*i+size)
                        seq = np.array([rng.choice(a) for a in np.array_split(sub, 5*size)])
                        sequence(parent, hist, seq, size, f"C-{i}-{offset}-{frac}-{size}", split, offset)
    print(task, len(samples), flush=True)


def select():
    rng = random.Random(618)
    rows = []
    groups = defaultdict(list)
    for r in samples:
        obs = r["obs"]
        if args.v17 and obs["signal"] == "hold":
            rows.append(r)
            continue
        group = "retry" if "failed" in obs else "update" if obs["signal"] == "update" else "start"
        if (args.forward or args.v16) and r["split"] == "train" and group == "start":
            # Prevent a weak initial classifier or readout on a very short prefix
            # from dominating the transfer policy. Never change a winner label.
            if not (args.v18 and r["task"] == "C") and r["label"] != {"A":"A0","B":"A2","C":"A7"}[r["task"]]:
                continue
        groups[(r["split"], r["task"], group)].append(r)
    for (split, task, group), batch in groups.items():
        if args.forward and split == "dev":
            continue
        rng.shuffle(batch)
        n = (dict(start=12, update=24 if task == "B" else 64, retry=10)[group]
             if split == "train" else dict(start=1, update=6 if task == "B" else 12, retry=2)[group])
        if args.horizon:
            n = dict(start=16, update=96, retry=24)[group]
        if args.v16 and split == "train":
            n = dict(start=12, update=32 if task == "B" else 96, retry=16)[group]
        # Preserve method diversity without duplicating rare states.
        if split == "train":
            bins = defaultdict(list)
            for row in batch:
                bins[row["label"]].append(row)
            for group_rows in bins.values():
                group_rows.sort(key=lambda r: r["margin"]/max(r["before"], .01), reverse=True)
            batch = [a[i] for i in range(len(batch)) for a in bins.values() if len(a)>i]
        rows.extend(batch[:n])
    if args.forward:
        if args.horizon:
            guard = json.loads((args.output.parent/"guard/meta.json").read_bytes())
            rows.extend(r for r in guard if r["split"] == "train" and r["task"] != "C")
        shared = json.loads((args.output.parent/"panel/meta.json").read_bytes())
        rows.extend(r for r in shared if r["split"] == "dev")
        if len(set(r["prompt"] for r in rows)) != len(rows):
            raise ValueError("duplicate prompt in supervised or evaluation data")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--v16", action="store_true", help="compact selector and v16 acceptance")
    parser.add_argument("--forward", action="store_true", help="include disjoint forward B histories")
    parser.add_argument("--horizon", action="store_true", help="two-block C labels, reuse guard A/B")
    parser.add_argument("--v17", action="store_true", help="single method response and C cold guard")
    parser.add_argument("--v18", action="store_true")
    parser.add_argument("--v19", action="store_true")
    parser.add_argument("--v20", action="store_true")
    args = parser.parse_args()
    args.v19 = args.v19 or args.v20
    args.v18 = args.v18 or args.v19
    args.v17 = args.v17 or args.v18
    args.v16 = args.v16 or args.v17
    if args.v16 and (args.forward or args.horizon):
        parser.error("use --v16 by itself")
    if args.horizon:
        args.forward = True
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False, mode=0o700)
    archive = ROOT/"dist"/("lora_ver20.zip" if args.v20 else "lora_ver19.zip" if args.v19 else "lora_ver18.zip" if args.v18 else "lora_ver17.zip" if args.v17 else "lora_ver16.zip" if args.v16 else "lora_ver14.zip")
    digest = sha256(archive.read_bytes()).hexdigest()
    if f"{digest}  {archive.name}" not in (ROOT/"SHA256SUMS").read_text().splitlines():
        raise ValueError("archive mismatch")
    samples, seen = [], set()
    with tempfile.TemporaryDirectory() as tmp, (dest/"trials.jsonl").open("x") as log:
        with ZipFile(archive) as z:
            z.extractall(tmp)
        sys.path.insert(0, str(Path(tmp)/"src"))
        import selector, adaptation, signals, drift
        from baselines.data import read_dataset
        from baselines.model import Model
        from evidence import TrainingSplit
        for task in ("C" if args.horizon else "CBA"):
            panel(task, Path(tmp))
            if args.v17:
                emit(dict(task=task, signal="hold", choices={"A8": None}),
                     task+"-no-change", "train", 0., {"A8": 0.}, {})
    rows = select()
    meta = dest/"meta.json"
    meta.write_text(json.dumps(rows, ensure_ascii=False, allow_nan=False))
    audit = dict(policy=archive.stem, sha256=sha256(meta.read_bytes()).hexdigest(), archive=digest,
                 data={k:sha256((args.data/k/"public/train.jsonl").read_bytes()).hexdigest() for k in "ABC"},
                 train=sum(r["split"] == "train" for r in rows), dev=sum(r["split"] == "dev" for r in rows))
    (dest/"audit.json").write_text(json.dumps(audit))
    print(audit,Counter((r["task"],r["label"]) for r in rows if r["split"]=="train"))
