"""Paired trajectory metrics and next-block audit of the v15 acceptance filter."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from replay_transfer import ROOT


def load(path):
    return list(map(json.loads, path.read_text().splitlines()))


def paired(root, run, group, version_pair=(14, 15)):
    records = []
    for version in version_pair:
        raw = load(root/f"{version}-{run}.jsonl")
        if run == "irregular":
            assert len(raw) == 200 and all(r["seed_base"] == 72413 and r["irregular"] for r in raw)
        else:
            assert len(raw) == 440
        digests = {s.split()[1]:s.split()[0] for s in (ROOT/"SHA256SUMS").read_text().splitlines()}
        assert all(r["sha256"] == digests[f"lora_ver{version}.zip"] for r in raw)
        if run == "confirm":
            assert all(r["seed_base"] == 32027 for r in raw)
        records.append([r for r in raw if group(r)])
    a, b = records
    key = lambda r: (r["fold"], r["skip"], r["schedule"], r["offset"], r["count"])
    assert list(map(key, a)) == list(map(key, b)) and len(set(map(key, b))) == len(b)
    x, y = [np.array([r["rmse"] for r in rows]) for rows in records]
    if version_pair == (14, 15):
        np.testing.assert_allclose(x[:, 0], y[:, 0], atol=1e-8)
    def stats(matrix):
        sq = matrix**2
        return dict(stages=np.sqrt(sq.mean(0)).tolist(), overall=np.sqrt(sq.mean()),
                    early=np.sqrt(sq[:, :2].mean()), late=np.sqrt(sq[:, 2:].mean()),
                    worst=matrix.max(), mean_worst=matrix.max(1).mean(),
                    devices=[np.sqrt(sq[[r["fold"] == f for r in b]].mean()) for f in range(4)])
    # Same-parent ablation. All alternatives are scored at each new parent,
    # even those that are not promoted. Only the gate is toggled here.
    checks = {}
    for action in ("A7", "A0", "A2", "A3"):
        trials = [g for r in b for g in r["gates"] if g["key"] == action]
        assert len(trials) == len(b)*4
        assert not any(g["passed"] and not g["validation"] for g in trials)
        veto = [g for g in trials if g["validation"] and not g["passed"]]
        def cost(rule):
            return np.sqrt(np.mean([g["after"] if g[rule] else g["before"] for g in trials]))
        checks[action] = dict(points=len(trials), veto=len(veto),
                              avoided=sum(g["after"] > g["before"]+1e-9 for g in veto),
                              missed=sum(g["before"] > g["after"]+1e-9 for g in veto),
                              reasons=dict(Counter(g["risk"] for g in veto)),
                              validation=cost("validation"), forward=cost("passed"))
    if version_pair == (15, 16):
        menu = [m for r in b for m in r["alternatives"]]
        # Next-block comparisons at the same released parent. No future
        # label is available to the online selector.
        checks["oracle"] = dict(
            best=float(np.sqrt(np.mean([min(m.values()) for m in menu]))),
            hold=float(np.sqrt(np.mean([m["hold"] for m in menu]))))
    delta = (y**2-x**2).mean(1)
    return dict(n=len(b), old=stats(x), new=stats(y), better=int(sum(delta < -1e-9)),
                worse=int(sum(delta > 1e-9)), gates=checks)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--v16", action="store_true")
    args = parser.parse_args()
    from functools import partial
    compare = partial(paired, args.folder, version_pair=(15, 16) if args.v16 else (14, 15))
    result = dict(primary=compare("primary", lambda r:r["schedule"] >= 1),
                  full=compare("primary", lambda r:r["schedule"] == 0),
                  extra=compare("extra", lambda r:r["schedule"] >= 2),
                  confirm=compare("confirm", lambda r:r["schedule"] >= 2))
    if args.v16 and (args.folder/"16-irregular.jsonl").exists():
        result["irregular"] = compare("irregular", lambda r:r["schedule"] >= 2)
    print(json.dumps(result, indent=2, allow_nan=False))
