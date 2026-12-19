"""Train-only v25 counterfactuals. The action is scored on the next unseen block."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import robust_v21 as protocol

ROOT = Path(__file__).resolve().parents[1]
VERSION = "lora_ver25"


def digest(data):
    return sha256(data).hexdigest()


def generate(data, cache, tmp, seed):
    import drift
    import device_state as state
    import selector
    from baselines.data import read_dataset
    from baselines.model import Model
    from evidence import TrainingSplit

    # Only A/B training-derived outcomes. No sampler or model checkpoint is read.
    raw = (cache/"meta.json").read_bytes()
    if digest(raw) != json.loads((cache/"audit.json").read_bytes())["sha256"]:
        raise ValueError("unverified action labels")
    seen, rows = set(), []

    def emit(row):
        obs = selector.small(row["obs"])
        key = digest(selector.dump(selector.transfer_messages(obs)).encode())
        if key not in seen:
            seen.add(key)
            rows.append(dict(row, obs=obs, prompt=key))

    for row in json.loads(raw):
        if row["task"] in ("A", "B"):
            row["obs"]["robust"] = True
            emit(row)

    path = data/"C/public/train.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    original = read_dataset(path, "regression", [], extend=True)
    x, y = original["x"], original["y"]
    units = state.sections(y)
    if len(units) != 4 or min(map(len, units)) < 25 or len(y) != len(lines):
        raise ValueError("expected v4 C training file")
    cfg = json.loads((data/"C/baselines/configs/C.json").read_bytes())
    settings = {k: cfg[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}

    def record(uid, split, signal, choices, evidence, scores, failed=None):
        choices = {k: v for k, v in choices.items() if k != failed}
        choices["A8"] = None
        obs = dict(task="C", signal=signal, choices=choices, fleet=evidence, clock=True, typed=True,
                   word=True, route=True, voluntary=True, robust=True, compact=True)
        if failed:
            obs["failed"] = [failed]
        effective = {key: scores[key] for key in choices}
        best = min(effective, key=effective.get)
        if effective[best] >= .99*effective["A8"]:
            best = "A8"
        emit(dict(id=uid, task="C", split=split, obs=obs, before=effective["A8"],
                  effective=effective, label=best))
        return best

    def error(pred, ids):
        return float(np.sqrt(np.mean((pred-y[ids])**2)))

    record("c-hold", "train", "hold", {}, [], {"A8": 0.})
    protocol.CASES = tuple(f"block_{i}" for i in range(12))
    for device, unit in enumerate(units):
        split = "dev" if device == 3 else "train"
        starts = {"A7": state.INITIAL["A7"], "A5": state.INITIAL["A5"]}
        for rep in range(4 if split == "train" else 1):
            if rep == 0:
                fit = np.concatenate([g for i, g in enumerate(units) if i != device])
            else:
                fit, _ = protocol.inner_split(units, (device,), seed+rep)
            if set(fit).intersection(unit):
                raise ValueError("contaminated target")
            source = tmp/"fit.jsonl"
            source.write_bytes(b"".join(lines[i] for i in fit))
            stats = {}
            train = TrainingSplit(read_dataset(source, "regression", [], extend=True, stats=stats),
                                  condition=stats)
            base = Model("regression", train["paths"], [], train["x"][:, :18], train["y"], **settings)
            base.meta["profile"] = "C"
            base.fit(train["x"][:, :18], train["y"], cfg["epochs"])
            initial = {a: state.fit(base, train, spec) for a, spec in starts.items()}
            ids = unit[:len(unit)//3]
            scores = {a: error(m.predict(x[ids]), ids) for a, m in initial.items()}
            scores["A8"] = error(base.predict(x[ids, :18]), ids)
            cold = state.evidence(base, train)
            uid = f"cold-{device}-{rep}"
            record(uid, split, "init", starts, cold, scores)
            for failed in starts:
                record(uid+failed, split, "init", starts, cold, scores, failed)
            if rep:
                continue
            projected = {k: drift.project(m, x) for k, m in initial.items()}
            for j, case in enumerate(protocol.CASES[:6 if split == "dev" else 12]):
                trace, _, offsets = protocol.plan(units, (device,), case, seed)
                blocks = trace.reshape(5, 5)
                origin = "A5" if j % 3 == 2 else "A7"
                parent, p = initial[origin], projected[origin]
                pending = []
                for stage, (release, future) in enumerate(zip(blocks, blocks[1:])):
                    pending.extend(np.delete(release, offsets[stage]))
                    added = np.asarray(pending)
                    tr = TrainingSplit(x=p[added], y=y[added], projected=True, new=np.ones(len(added), bool),
                                       sha256=digest(b"".join(lines[i] for i in added)))
                    obs = state.evidence(parent, tr)
                    models = {a: state.fit(parent, tr, spec) for a, spec in state.UPDATE.items()}
                    models["A8"] = parent
                    # Forecast losses supervise the action only. They never
                    # populate the prompt, fitted parameters or rollout policy.
                    losses = {a: error(state.predict(m.meta["signal_v5"], p[future]), future)
                              for a, m in models.items()}
                    uid = f"release-{device}-{j}-{stage}"
                    record(uid, split, "update", state.UPDATE, obs, losses)
                    if j % 2 == 0:
                        fail = ("A7", "A0")[(stage+j//2) % 2]
                        record(uid+fail, split, "update", state.UPDATE, obs, losses, fail)
                    action = ("A7", "A0", "A7", "A8")[(j+stage) % 4]
                    if action != "A8":
                        pending.clear()
                    parent = models[action]
    return rows, original["sha256"], digest(raw)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for arg in ("data", "ab_labels", "output"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--seed", type=int, default=2525)
    args = parser.parse_args()
    archive = ROOT/"dist"/(VERSION+".zip")
    source = digest(archive.read_bytes())
    if f"{source}  {archive.name}" not in (ROOT/"SHA256SUMS").read_text().splitlines():
        raise ValueError("unverified ZIP")
    with TemporaryDirectory() as folder:
        with ZipFile(archive) as z:
            z.extractall(folder)
        sys.path.insert(0, str(Path(folder)/"src"))
        rows, train_digest, labels = generate(args.data, args.ab_labels, Path(folder), args.seed)
    if len(set(r["id"] for r in rows)) != len(rows):
        raise ValueError("duplicate identifiers")
    args.output.mkdir(parents=True, exist_ok=False)
    meta = (json.dumps(rows, ensure_ascii=False, allow_nan=False)+"\n").encode()
    (args.output/"meta.json").write_bytes(meta)
    counts = Counter("-".join([r["split"], r["task"], r["obs"]["signal"], r["label"]]) for r in rows)
    audit = dict(policy=VERSION, archive=source, sha256=digest(meta), seed=args.seed,
                 data=train_digest, ab_labels=labels, counts=counts)
    (args.output/"audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(counts, ensure_ascii=False))
