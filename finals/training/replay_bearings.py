"""B rolling-origin diagnostic. Fixed action, one trial per release, no SDK retries."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def replay(data, action):
    import drift
    import signals
    from baselines.data import read_dataset
    from baselines.model import Model
    from evidence import TrainingSplit

    base = data/"B"
    train, val = [read_dataset(base/"public"/(s+".jsonl"), "regression", [], extend=True)
                  for s in ("train", "validation")]
    if not set(train["ids"]).isdisjoint(val["ids"]):
        raise ValueError("overlapping ids")
    x, y = train["x"], train["y"]
    cfg = json.loads((base/"baselines/configs/B.json").read_text())
    settings = {k: cfg[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}
    windows = [(len(y)-size, size) for size in (390, 780, 585)]
    windows.extend((len(y)-i*195, 195) for i in range(9, 0, -1))
    extra = [(len(y)-size, size) for size in (260, 325, 455, 650)]
    for cut, size in windows + extra:
        parent = Model("regression", train["paths"], [], x[:cut, :8], y[:cut], **settings)
        parent.meta["profile"] = "B"
        parent.fit(x[:cut, :8], y[:cut], cfg["epochs"])
        prefix = TrainingSplit(x=x[:cut], y=y[:cut], sha256=hashlib.sha256(x[:cut].tobytes()).hexdigest())
        model = signals.fit(parent, prefix, signals.PLANS["B"]["A2"])
        before, initial = signals.measure(parent, val), signals.measure(model, val)
        passed = initial["rmse"] < before["rmse"] and signals.guard(before, initial)
        # Isolate update quality conditional on the same forward start. Report
        # the initial gate separately even for prefixes which would fail it.
        z = drift.project(model, np.vstack((x[cut:cut+size], val["x"])))
        targets = np.r_[y[cut:cut+size], val["y"]]
        for offset in range(5):
            active = model
            held = np.arange(size, len(targets))
            scores, adopted = [], []
            for stage, block in enumerate(np.array_split(np.arange(size), 5)):
                residual = drift.corrected(active.meta, z[block])-targets[block]
                scores.append(float(np.sqrt(np.mean(residual**2))))
                if stage == 4:
                    break
                fresh = block[offset::5]
                added = np.setdiff1d(block, fresh)
                mask = np.r_[np.zeros(len(held), bool), np.ones(len(fresh), bool)]
                held = np.r_[held, fresh]
                check = dict(projected=True, x=z[held], y=targets[held], new=mask)
                update = TrainingSplit(projected=True, x=z[added], y=targets[added],
                                       new=np.ones(len(added), bool),
                                       sha256=hashlib.sha256(z[added].tobytes()).hexdigest())
                trial = signals.fit(active, update, drift.ADAPT["B"][action])
                a, b = signals.measure(active, check), signals.measure(trial, check)
                if (drift.forward_review("B", active, trial, update, a, b)["passed"]
                        if hasattr(drift, "forward_review") else drift.accept("B", a, b)):
                    active = trial
                    adopted.append(stage+1)
            yield dict(cut=cut, size=size, offset=offset, action=action, initial_pass=passed,
                       extra=(cut, size) in extra, rmse=scores, adopted_after=adopted)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("version", choices=["lora_ver10", "lora_ver11", "lora_ver12", "lora_ver13", "lora_ver14", "lora_ver15", "lora_ver16"])
    parser.add_argument("--action", choices=["A0", "A2"], default="A2")
    args = parser.parse_args()
    path = ROOT/"dist"/(args.version+".zip")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if f"{digest}  {path.name}" not in (ROOT/"SHA256SUMS").read_text().splitlines():
        raise ValueError("archive mismatch")
    with TemporaryDirectory() as tmp:
        with ZipFile(path) as archive:
            archive.extractall(tmp)
        sys.path.insert(0, str(Path(tmp)/"src"))
        for row in replay(args.data, args.action):
            print(json.dumps(row, allow_nan=False))
