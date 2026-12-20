"""Combine paired forward replays. No sampling and no training.

The ver33 fixed control must be identical in each supplied report. Check
source, row selection, checkpoints and round-level decisions on disk first.
"""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import numpy as np

from bench_random_v34 import inspect, summary
from eval_live_v34 import archive, sampler


def load(file):
    return json.loads(file.read_bytes())


def key(row):
    return row["device"], row["seed"]


def collect(data, folders, version, label, weights=None):
    ids = set()
    sessions = set()
    uri = sampler(weights) if weights else None
    for folder in folders:
        manifest = load(folder/"manifest.json")
        stamp = archive(int(version[1:]))
        assert manifest["packages"] == {"v33": archive(33), version: stamp}
        assert manifest["policy"] == ("live" if weights else "fixed")
        saved = load(folder/"paired.json")["windows"]
        assert len(saved) == len(manifest["jobs"])
        for row, job in zip(saved, manifest["jobs"], strict=True):
            idx = key(row)
            assert key(job) == idx and idx not in ids
            ids.add(idx)
            entry = data.setdefault(idx, dict(source=manifest["source"], job=job, v33=row["v33"]))
            assert (entry["source"], entry["job"], entry["v33"]) == (manifest["source"], job, row["v33"])
            pair, observed, session = inspect(folder, job, version, stamp,
                                               tuple(manifest.get("actions", ())), uri)
            assert pair == entry.setdefault("pair", pair)
            assert row[version] == observed and label not in entry
            if uri:
                assert session and session not in sessions
                sessions.add(session)
            entry[label] = observed
    assert len(ids) == 36 and ids == set(data)


def compare(args):
    data = {}
    collect(data, [args.fixed], "v36", "fixed")
    collect(data, args.previous, "v35", "v35", args.old_weights)
    labels = ["v33", "v35", "fixed"]
    if args.live:
        collect(data, args.live, "v36", "live", args.weights)
        labels.append("live")
    result = {}
    for group in [None, 0, 1, 2, 3]:
        rows = [row for (d, s), row in sorted(data.items()) if group is None or d == group]
        assert len(rows) == (36 if group is None else 9)
        stats = summary(rows, labels)
        for label in labels:
            tab = stats[label]
            tab["first_action"] = Counter(r[label]["actions"][0] for r in rows)
            tab["first_update"] = Counter(r[label]["actions"][2] for r in rows)
            tab["by_baseline"] = {}
            for control in labels[:labels.index(label)]:
                delta = np.array([[r[label]["rmse"]-r[control]["rmse"],
                                   *np.subtract(r[label]["stages"], r[control]["stages"]),
                                   r[label]["final"]-r[control]["final"]] for r in rows])
                tab["by_baseline"][control] = dict(wins=(delta < -1.e-7).sum(0).tolist(),
                                                    losses=(delta > 1.e-7).sum(0).tolist())
        result["all" if group is None else str(group)] = stats
    args.out.mkdir(parents=True, exist_ok=False)
    with (args.out/"comparison.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["版本", "设备序号", "种子", "S1", "S2", "S3", "S4", "S5", "合并RMSE",
                         "终态回看RMSE", "采样Token", "动作", "采用轮次"])
        for (d, s), row in sorted(data.items()):
            for name in labels:
                r = row[name]
                writer.writerow([name, d+1, s, *r["stages"], r["rmse"], r["final"], r["tokens"],
                                 " ".join(r["actions"]), " ".join(map(str, r["adopted"]))])
    (args.out/"comparison.json").write_text(json.dumps(result, allow_nan=False, indent=2)+"\n")
    for name in labels:
        tab = result["all"][name]
        print(name, *(round(n, 5) for n in [*tab["stages"], tab["rmse"], tab["worst_window"],
                                             tab["final"]]), tab["tokens"], tab["first_update"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixed", "out", "old_weights"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--previous", nargs="+", type=Path, required=True)
    parser.add_argument("--live", nargs="+", type=Path)
    parser.add_argument("--weights", type=Path)
    options = parser.parse_args()
    if bool(options.live) != bool(options.weights):
        parser.error("live runs require their matching sampler")
    compare(options)
