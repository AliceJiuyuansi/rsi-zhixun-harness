"""Leave one training engine out and perturb its cold affinity strength."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from cold_v33 import weights

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
import affinity_v34 as af
import device_state as ds
from baselines.data import read_dataset
from baselines.model import Model
from evidence import TrainingSplit


def run(data):
    cfg = json.loads((data/"C/baselines/configs/C.json").read_bytes())
    settings = {k: cfg[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}
    train = data/"C/public/train.jsonl"
    lines = train.read_bytes().splitlines(keepends=True)
    source = read_dataset(train, "regression", [], extend=True)
    y = source["y"]
    groups = ds.sections(y)
    out = {}
    for i, g in enumerate(groups):
        with TemporaryDirectory() as tmp:
            fn = Path(tmp)/"fit.jsonl"
            fn.write_bytes(b"".join(lines[j] for k, b in enumerate(groups) if k != i for j in b))
            stats = {}
            t = TrainingSplit(read_dataset(fn, "regression", [], extend=True, stats=stats), condition=stats)
        x = t["x"][:, :18]
        m = Model("regression", t["paths"], [], x, t["y"], **settings)
        m.meta["profile"] = "C"
        m.fit(x, t["y"], cfg["epochs"])
        for key, spec in ds.COLD.items():
            model = ds.fit(m, t, spec)
            h = model.meta["signal_v5"]
            for gain in ([0.] if key == "A1" else [0., .02, .05, .08, .12, .16, .2, .25, .35, .5, .75, 1.]):
                original = af.GAINS.copy()
                try:
                    if "engine" in spec:
                        af.GAINS[spec["engine"]] = gain
                    # Isolate the full numerical model, without the serving approximation.
                    p = ds.project(model, source["x"][g])
                finally:
                    af.GAINS.update(original)
                err = ds.predict(h, p)-y[g]
                result = out.setdefault(f"{key}-{gain}", {})
                for k, w in weights(len(g)).items():
                    result.setdefault(k, []).append(float((w@err**2)**.5))
    return out


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    raw = run(args.data)
    with args.out.open("x") as file:
        json.dump(raw, file, indent=2)
    for key, row in raw.items():
        print(key, " ".join(f"{np.sqrt(np.mean(np.square(v))):.4f}" for v in row.values()))
