"""Matched, legal one-step C counterfactuals. No retrospective routing."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
from oracle_v25 import ROOT, schedules


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def summary(rows):
    result = {}
    for key in ("incumbent", "carry", "oracle", "hold"):
        errors = np.array([[r[key] for r in fold] for fold in rows])
        result[key] = dict(stages=np.sqrt(np.mean(errors**2, 0)).tolist(),
                           pooled=float(np.sqrt(np.mean(errors**2))),
                           worst=float(errors.max()), per_engine=errors.tolist())
    return result


def evaluate(data, tmp):
    archive = ROOT/"dist/lora_ver32.zip"
    checksum = digest(archive.read_bytes())
    if f"{checksum}  {archive.name}" not in (ROOT/"SHA256SUMS").read_text().splitlines():
        raise ValueError("unverified C source")
    with ZipFile(archive) as z:
        z.extractall(tmp)
    sys.path.insert(0, str(tmp/"src"))
    import decision
    import device_state as state
    import drift
    import signals
    from baselines.data import read_dataset
    from baselines.model import Model
    from evidence import TrainingSplit
    assert decision.VERSION == "lora_ver32"
    config = (data/"C/baselines/configs/C.json").read_bytes()
    cfg = json.loads(config)
    settings = {k: cfg[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}
    path = data/"C/public/train.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    full = read_dataset(path, "regression", [], extend=True)
    # Official validation is confined to model selection. Supervision is
    # built independently by trio_panel_v32 from the training file alone.
    audit = read_dataset(path.with_name("validation.jsonl"), "regression", [], extend=True)
    assert not set(full["ids"]).intersection(audit["ids"])
    units = state.sections(full["y"])
    assert len(units) == 4 and min(map(len, units)) >= 25
    results, folds = {}, []
    for device, unit in enumerate(units):
        source = tmp/"source.jsonl"
        source.write_bytes(b"".join(lines[j] for i, g in enumerate(units) if i != device for j in g))
        stats = {}
        train = TrainingSplit(read_dataset(source, "regression", [], extend=True, stats=stats), condition=stats)
        x, y = full["x"][unit], full["y"][unit]
        start = train["x"][:, :18]
        base = Model("regression", train["paths"], [], start, train["y"], **settings)
        base.meta["profile"] = "C"
        base.fit(start, train["y"], cfg["epochs"])
        save = tmp/"parent.npz"

        def fingerprint(model):
            save.unlink(missing_ok=True)
            model.save(save)
            return digest(save.read_bytes())

        first_hash = fingerprint(base)
        before = signals.measure(base, audit)
        pilot = {"A8": base.predict(x[:, :18])}
        init = {}
        for key, spec in state.INITIAL.items():
            model = state.fit(base, train, spec)
            stats = signals.measure(model, audit)
            ok = stats["rmse"] < before["rmse"] and signals.guard(before, stats)
            init[key] = bool(ok)
            pilot[key] = model.predict(x) if ok else pilot["A8"]
            if key == "A1":
                seed = model
        assert fingerprint(base) == first_hash and init["A1"]
        held = state.project(seed, x)
        validation = state.project(seed, audit["x"])
        folds.append(dict(train=train["sha256"], initial=first_hash, accepted=init))

        def block(pred, ids, primary, parent, accepted):
            rmse = {k: float(np.sqrt(np.mean((p-y[ids])**2))) for k, p in pred.items()}
            winner = min(rmse, key=rmse.get)
            return dict(incumbent=rmse[primary], carry=rmse["A1"], oracle=rmse[winner],
                        hold=rmse["A8"], winner=winner, scores=rmse,
                        parent=parent, passed=accepted, target=digest(b"".join(lines[j] for j in unit[ids])))

        for schedule, ids in schedules(np.arange(len(unit))):
            chunks = ids.reshape(5, 5)
            first = chunks[0]
            rows = [block({k: p[first] for k, p in pilot.items()}, first, "A6", first_hash, init)]
            parent, seen, checks = seed, [], []
            for release, target in zip(chunks, chunks[1:]):
                checks.append(release[0])
                seen.extend(release[1:])
                tr = TrainingSplit(x=held[seen], y=y[seen], projected=True, new=np.ones(len(seen), bool),
                                   sha256=digest(b"".join(lines[j] for j in unit[seen])))
                val = dict(x=np.vstack((validation, held[checks])), y=np.r_[audit["y"], y[checks]])
                val["new"] = np.arange(len(val["y"])) == len(val["y"])-1
                ref = drift.measure(parent, val)
                stamp = fingerprint(parent)
                branches, ok = {"A8": parent}, {}
                for k, spec in drift.updates("C", parent.meta["signal_v5"], len(seen)).items():
                    child = state.fit(parent, tr, spec)
                    _, check = drift.select_update("C", parent, child, tr, ref, val)
                    ok[k] = bool(check["passed"] and check["validation"])
                    branches[k] = child if ok[k] else parent
                assert fingerprint(parent) == stamp
                outputs = {k: state.predict(m.meta["signal_v5"], held[target]) for k, m in branches.items()}
                rows.append(block(outputs, target, "A7", stamp, ok))
                # No oracle feedback. The next shared prefix always follows carry.
                if ok["A1"]:
                    seen.clear()
                    parent = branches["A1"]
            results.setdefault(schedule, []).append(rows)
    return dict(archive=checksum, source=full["sha256"], validation=audit["sha256"],
                seed=cfg["seed"], config=digest(config), folds=folds,
                protocol="teacher, one attempt per release, A1 prefix, rejected = hold",
                modes={k: summary(v) for k, v in results.items()}, details=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    with TemporaryDirectory() as folder:
        result = evaluate(args.data, Path(folder))
    with args.out.open("x") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
    for name, table in result["modes"].items():
        for k in ("incumbent", "carry", "oracle"):
            print(name, k, np.round(table[k]["stages"], 3))
