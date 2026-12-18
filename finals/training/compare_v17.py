"""Pair v16 / v17 trajectories, checking stage order, seeds and release identity."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from replay_transfer import ROOT


def key(row):
    return tuple(row.get(k) for k in ("fold", "skip", "schedule", "offset", "count",
                                      "seed_base", "irregular", "action", "update", "strategy"))


def read(path, version):
    digest, = [s.split()[0] for s in (ROOT/"SHA256SUMS").read_text().splitlines()
               if s.endswith(f"  lora_ver{version}.zip")]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows or len(set(map(key, rows))) != len(rows):
        raise ValueError("empty or duplicate trajectories")
    for r in rows:
        if r["sha256"] != digest or len(r["rmse"]) != 5 or not np.isfinite(r["rmse"]).all():
            raise ValueError("invalid release or metrics")
    return rows


def summarize(records):
    errors = np.array([r["rmse"] for r in records])
    bias = np.array([r["bias"] for r in records])
    def rms(x, axis=None):
        return np.sqrt((x*x).mean(axis))
    stats = dict(n=len(records), pooled=rms(errors), worst=float(errors.max()),
                 mean_worst=errors.max(1).mean(), signed=bias.mean(0).tolist(),
                 absolute_bias=np.abs(bias).mean(0).tolist(), stages=rms(errors, 0).tolist(),
                 later=rms(errors[:, 1:]), adopted=np.mean([len(r["adopted_after"]) for r in records]))
    if "retrospective" in records[0]:
        stats["retrospective"] = rms(np.array([r["retrospective"] for r in records]))
    return stats


def compare(group, a, b, writer):
    if not a or list(map(key, a)) != list(map(key, b)):
        raise ValueError("unmatched trajectories")
    x, y = [np.array([r["rmse"] for r in rows]) for rows in (a, b)]
    delta = (y*y-x*x).mean(1)
    for r, s, loss in zip(a, b, delta, strict=True):
        writer.writerow([group, r["fold"], r["skip"], r["schedule"], r["offset"], r["count"],
                         *r["rmse"], *s["rmse"], loss, r.get("retrospective"), s.get("retrospective")])
    return dict(v16=summarize(a), v17=summarize(b), better=int(sum(delta < -1.e-8)),
                worse=int(sum(delta > 1.e-8)), same_later=int(sum(abs(y[:,1:]-x[:,1:]).max(1)<1.e-8)),
                by_engine=[dict(v16=summarize([r for r in a if r["fold"] == i]),
                                v17=summarize([r for r in b if r["fold"] == i])) for i in range(4)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    out = {}
    with (args.folder/"paired.csv").open("x", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run","fold","skip","schedule","offset","count",
                    *[f"v{v}_s{i}" for v in (16,17) for i in range(1,6)],
                    "delta_mse","v16_retrospective","v17_retrospective"])
        for name in args.names:
            old, new = [read(args.folder/f"{v}-{name}.jsonl", v) for v in (16, 17)]
            if list(map(key, old)) != list(map(key, new)):
                raise ValueError("mismatched schedules")
            for mode in ("dense", "sparse"):
                group = name + "-" + mode
                a, b = [[r for r in rows if (r["schedule"] != 0) == (mode == "sparse")
                         and (name != "irregular" or r["schedule"] > 1)] for rows in (old, new)]
                if a:
                    out[group] = compare(group, a, b, w)
    print(json.dumps(out, allow_nan=False, indent=2))
