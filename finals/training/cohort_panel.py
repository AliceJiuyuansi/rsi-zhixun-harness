"""Offline counterfactuals from C train.jsonl only. Hold an entire unit out of SFT."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def generate(source, tmp, log):
    import adaptation
    import drift
    import selector
    import signals
    from baselines.data import read_dataset
    from baselines.model import Model
    from evidence import TrainingSplit

    path = source/"C/public/train.jsonl"
    raw = path.read_bytes().splitlines(keepends=True)
    original = read_dataset(path, "regression", [], extend=True)
    x, y = original["x"], original["y"]
    units = np.split(np.arange(len(y)), np.flatnonzero(np.diff(y) > 0)+1)
    if len(units) != 4 or min(map(len, units)) < 50:
        raise ValueError("expected four public training trajectories")
    config = json.loads((source/"C/baselines/configs/C.json").read_bytes())
    settings = {k: config[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}
    rows, seen = [], set()
    for i, unit in enumerate(units):
        split = "dev" if i == 3 else "train"
        available = np.concatenate([u for j, u in enumerate(units[:3]) if j != i])
        # History, parent fitting, observed cohort and future block are disjoint.
        hist, fit = available[::6], np.delete(available, np.arange(0, len(available), 6))
        assert not np.intersect1d(available, unit).size
        model = Model("regression", original["paths"], [], x[fit, :18], y[fit], **settings)
        model.meta["profile"] = "C"
        model.fit(x[fit, :18], y[fit], config["epochs"])
        data = SimpleNamespace(train_path=tmp/"fit", validation_path=tmp/"history")
        for file, idx in [(data.train_path, fit), (data.validation_path, hist)]:
            file.write_bytes(b"".join(raw[j] for j in idx))
        train, _ = drift.splits(model, data, tmp)
        parent = signals.fit(model, train, signals.PLANS["C"]["A7"])
        z = drift.project(parent, x[np.r_[hist, unit]])
        historical, held = z[:len(hist)], z[len(hist):]
        for distance, size in [(1, 5), (1, 10), (2, 5), (3, 5), (4, 5)]:
            for start in range(0, len(unit)-distance*(2*size-1), 4):
                block, nxt = np.arange(start, start+distance*2*size, distance).reshape(2, size)
                audit, add = block[::5], np.delete(block, np.arange(0, size, 5))
                digest = sha256(b"".join(raw[k] for k in unit[add])).hexdigest()
                t = TrainingSplit(x=held[add], y=y[unit[add]], new=np.ones(len(add), bool),
                                  projected=True, sha256=digest)
                val = dict(x=np.vstack((historical, held[audit])), y=y[np.r_[hist, unit[audit]]],
                           new=np.r_[np.zeros(len(hist), bool), np.ones(len(audit), bool)], projected=True)
                a = signals.measure(parent, val)
                number = 3+2*min(3, start*5//len(unit))
                opts, obs = drift.menu(parent.meta, digest, a, [], number, len(add))
                stats = adaptation.summary(parent.meta["signal_v5"], t)
                obs.update(train_error=[stats["residual"], stats["over"]], cohort=adaptation.describe(stats))
                obs = selector.small(obs)
                prompt = sha256(selector.dump(selector.transfer_messages(obs)).encode()).hexdigest()
                if prompt in seen:
                    continue
                seen.add(prompt)

                def loss(model):
                    err = drift.corrected(model.meta, held[nxt]) - y[unit[nxt]]
                    return float(np.sqrt(np.mean(err**2)))

                before, effective, actions = loss(parent), {}, {}
                for key, spec in opts.items():
                    child = signals.fit(parent, t, spec)
                    b = signals.measure(child, val)
                    accepted = drift.accept("C", a, b)
                    effective[key] = loss(child) if accepted else before
                    actions[key] = dict(accepted=accepted, raw=loss(child), validation=b)
                label = min(effective, key=effective.get)
                margin = max(effective.values()) - min(effective.values())
                ident = f"C-{i}-{distance}-{size}-{start}"
                print(json.dumps(dict(id=ident, split=split, parent=train["sha256"], cohort=digest,
                                      action=actions, before=before, margin=margin)), file=log)
                if margin < .1 and split == "train":
                    continue
                if split == "dev" and start % 8:
                    continue
                rows.append(dict(id=ident, task="C", split=split, prompt=prompt, obs=obs,
                                 label=label, before=before, effective=effective, margin=margin))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    dest = args.output
    dest.mkdir(parents=True, exist_ok=False, mode=0o700)
    archive = ROOT/"dist/lora_ver10.zip"
    digest = sha256(archive.read_bytes()).hexdigest()
    if f"{digest}  {archive.name}" not in (ROOT/"SHA256SUMS").read_text().splitlines():
        raise ValueError("archive mismatch")
    with tempfile.TemporaryDirectory() as tmp, (dest/"trials.jsonl").open("x") as log:
        with ZipFile(archive) as z:
            z.extractall(tmp)
        sys.path.insert(0, str(Path(tmp)/"src"))
        rows = generate(args.data, Path(tmp), log)
    meta = dest/"meta.json"
    meta.write_text(json.dumps(rows, ensure_ascii=False, allow_nan=False))
    audit = dict(policy="lora_ver10", sha256=sha256(meta.read_bytes()).hexdigest(), archive=digest,
                 data=sha256((args.data/"C/public/train.jsonl").read_bytes()).hexdigest(),
                 train=sum(r["split"] == "train" for r in rows), dev=sum(r["split"] == "dev" for r in rows))
    (dest/"audit.json").write_text(json.dumps(audit))
    print(audit)
