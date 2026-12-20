"""Train-only C oracle. Compare alternatives on a fixed cold choice followed by A7.

Each Oracle decision uses hindsight for reporting only. No selected label,
prediction, held-device identifier or schedule is fed to the next decision.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
VERSION = "lora_ver25"
DEFAULT_COLD = ("A7", "A5")


def digest(data):
    return sha256(data).hexdigest()


def schedules(unit):
    size = len(unit)
    yield "sparse", unit[np.linspace(0, size-1, 25).round().astype(int)]
    for name, start in (("early", 0), ("middle", (size-25)//2), ("late", size-25)):
        yield name, unit[start:start+25]


def summarize(rows):
    # Equal-size blocks. Pool squared errors, not RMSEs.
    result = {}
    for name in ("primary", "alternative", "hold", "oracle"):
        rmse = np.array([[stage[name] for stage in fold] for fold in rows])
        result[name] = dict(per_device=rmse.tolist(),
                            per_fold=np.sqrt((rmse**2).mean(1)).tolist(),
                            stages=np.sqrt((rmse**2).mean(0)).tolist(),
                            pooled=float(np.sqrt((rmse**2).mean())),
                            worst=float(rmse.max()))
    result["winners"] = [[stage["winner"] for stage in fold] for fold in rows]
    if len(rows[0][0].get("scores", {})) > 3:
        result["cold_per_device"] = [fold[0]["scores"] for fold in rows]
    return result


def evaluate(data, tmp, cold=DEFAULT_COLD):
    import device_state as state
    from baselines.data import read_dataset
    from baselines.model import Model
    from evidence import TrainingSplit

    path = data/"C/public/train.jsonl"
    lines = path.read_bytes().splitlines(keepends=True)
    original = read_dataset(path, "regression", [], extend=True)
    x, y = original["x"], original["y"]
    units = np.split(np.arange(len(y)), np.flatnonzero(np.diff(y) > 0)+1)
    if len(units) != 4 or min(map(len, units)) < 25 or len(y) != len(lines):
        raise ValueError("expected four complete v4 C training devices")
    config = (data/"C/baselines/configs/C.json").read_bytes()
    cfg = json.loads(config)
    settings = {k: cfg[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}
    results, folds = {}, []

    def content(ids):
        return b"".join(lines[i] for i in ids)

    def block(predictions, ids, primary="A7", alternative="A0"):
        scores = {a: float(np.sqrt(np.mean((p-y[ids])**2))) for a, p in predictions.items()}
        winner = min(scores, key=scores.get)
        return dict(primary=scores[primary], alternative=scores[alternative], scores=scores,
                    hold=scores["A8"], oracle=scores[winner], winner=winner)

    for device, unit in enumerate(units):
        fit = np.concatenate([g for i, g in enumerate(units) if i != device])
        source = tmp/"fit.jsonl"
        source.write_bytes(content(fit))
        stats = {}
        train = TrainingSplit(read_dataset(source, "regression", [], extend=True, stats=stats),
                              condition=stats)
        features = train["x"][:, :18]
        base = Model("regression", train["paths"], [], features, train["y"], **settings)
        base.meta["profile"] = "C"
        base.fit(features, train["y"], cfg["epochs"])
        starts = {a: state.fit(base, train, state.INITIAL[a]) for a in cold}
        projections = {a: state.project(m, x[unit]) for a, m in starts.items()}
        scored = {}
        folds.append(dict(device=device, train=train["sha256"], scored=scored))
        for mode, local in schedules(np.arange(len(unit))):
            scored[mode] = digest(content(unit[local]))
            blocks = local.reshape(5, 5)
            first = blocks[0]
            predictions = {a: state.predict(m.meta["signal_v5"], projections[a][first])
                           for a, m in starts.items()}
            predictions["A8"] = base.predict(x[unit[first], :18])
            rows = [block(predictions, unit[first], *cold[:2])]
            parent, p = starts[cold[0]], projections[cold[0]]
            for release, target in zip(blocks, blocks[1:]):
                added = release[1:]  # The first row is reserved for audit, never fitted.
                tr = TrainingSplit(x=p[added], y=y[unit[added]], projected=True, new=np.ones(4, bool),
                                   sha256=digest(content(unit[added])))
                models = {a: state.fit(parent, tr, state.UPDATE[a]) for a in ("A7", "A0")}
                models["A8"] = parent
                predictions = {a: state.predict(m.meta["signal_v5"], p[target])
                               for a, m in models.items()}
                rows.append(block(predictions, unit[target]))
                parent = models["A7"]
            results.setdefault(mode, []).append(rows)
    return dict(policy=VERSION, data=original["sha256"], config=digest(config), seed=cfg["seed"],
                rollout="unconditional A7" if cold[0] == "A7" else f"{cold[0]} then unconditional A7",
                folds=folds, block_size=5, cold_candidates=cold,
                actions=dict(primary=[cold[0]]+["A7"]*4, alternative=[cold[1]]+["A0"]*4, hold=["A8"]*5),
                modes={mode: summarize(rows) for mode, rows in results.items()})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("--version", choices=("lora_ver25", "lora_ver26", "lora_ver27", "lora_ver28", "lora_ver29", "lora_ver30"), default=VERSION)
    cli.add_argument("--actions", choices=(*DEFAULT_COLD, "A3", "A4", "A6"), nargs="+", default=DEFAULT_COLD,
                     help="v29 cold choices: primary rollout, alternative, optional other Oracle candidates.")
    args = cli.parse_args()
    if len(args.actions) < 2 or len(set(args.actions)) != len(args.actions):
        cli.error("select at least two distinct cold actions")
    if tuple(args.actions) != DEFAULT_COLD and args.version not in ("lora_ver29", "lora_ver30"):
        cli.error("custom actions require lora_ver29 or newer")
    VERSION = args.version
    archive = ROOT/"dist"/(VERSION+".zip")
    source = digest(archive.read_bytes())
    if f"{source}  {archive.name}" not in (ROOT/"SHA256SUMS").read_text().splitlines():
        raise ValueError("unverified ZIP")
    with TemporaryDirectory() as folder:
        with ZipFile(archive) as z:
            z.extractall(folder)
        sys.path.insert(0, str(Path(folder)/"src"))
        report = evaluate(args.data, Path(folder), args.actions)
    print(json.dumps(dict(report, archive=source), allow_nan=False, indent=2))
