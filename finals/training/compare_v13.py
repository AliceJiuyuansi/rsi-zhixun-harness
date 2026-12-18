"""Check matched archive identities, compare errors, and bound one-step selection gains."""
import argparse
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def panel(path, sha):
    records = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = row["fold"], row["skip"], row["schedule"]
        if (key in records or row["sha256"] != sha or row["action"] != "A7"
                or row["offset"] != max(row["schedule"]-2, 0) % 5
                or (row["schedule"] and row["count"] != 25)):
            raise ValueError(f"mismatched row in {path}")
        records[key] = row
    keys = [(i, s, j) for i in range(4) for s in (0., .1, .2, .3, .4) for j in range(22)]
    if set(keys) != set(records):
        raise ValueError(f"incomplete replay in {path}")
    return [records[k] for k in keys]


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def metrics(rows):
    sample = [r for r in rows if r["schedule"]]
    full = [r for r in rows if not r["skip"] and not r["schedule"]]
    weights = [list(map(len, np.array_split(np.arange(r["count"]), 5))) for r in full]
    error = np.array([r["rmse"] for r in sample])
    if error.shape != (420, 5) or not np.isfinite(error).all():
        raise ValueError("bad stage metrics")
    full_mse = np.square([r["rmse"] for r in full])
    means = lambda name: np.mean([r[name] for r in sample], axis=0).tolist()
    result = dict(stages=np.sqrt(np.mean(error**2, 0)).tolist(),
                  early=rms(error[:, :2]), late=rms(error[:, 2:]), worst=float(error.max()),
                  bias=means("bias"), active=means("rates"), overall=rms(error),
                  origins=[rms([r["rmse"] for r in sample if r["skip"] == s])
                           for s in (0., .1, .2, .3, .4)],
                  units=[rms([r["rmse"] for r in sample if r["fold"] == i]) for i in range(4)],
                  full=float(np.sqrt(np.average(full_mse, weights=weights))))
    if sample[0]["alternatives"]:
        menus = [m for r in sample for m in r["alternatives"]]
        if len(menus) != 4*len(sample):
            raise ValueError("missing paired alternatives")
        np.testing.assert_allclose([m["A7"] for m in menus], error[:, 1:].flatten()**2,
                                   rtol=1.e-7, atol=1.e-8)
        result["same_parent"] = {k: float(np.sqrt(np.mean([m[k] for m in menus]))) for k in menus[0]}
        result["oracle"] = float(np.sqrt(np.mean([min(m.values()) for m in menus])))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", type=Path)
    args = parser.parse_args()
    sums = {line.split()[1]: line.split()[0] for line in (ROOT/"SHA256SUMS").read_text().splitlines()}
    base = panel(args.logs/"previous.jsonl", sums["lora_ver12.zip"])
    for tag in ("previous", "thermal", "thermal_fade", "signed", "signed_fade", "transfer", "release"):
        rows = base if tag == "previous" else panel(args.logs/(tag+".jsonl"), sums["lora_ver13.zip"])
        if tag == "thermal":
            np.testing.assert_allclose([r["rmse"] for r in base], [r["rmse"] for r in rows], atol=1.e-7)
        if any(a["count"] != b["count"] for a, b in zip(base, rows)):
            raise ValueError("mismatched trajectories")
        print(json.dumps(dict(name=tag, **metrics(rows)), allow_nan=False))
