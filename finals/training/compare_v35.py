"""Compare disjoint sections of the random SDK replay with the saved ver34 run."""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from bench_random_v34 import SEEDS, archive, check, inspect, sampler


def collect(inputs, version, weights):
    results = {}
    sessions = set()
    uri = sampler(weights)
    stamp = archive(version[1:])
    for root in inputs:
        manifest = json.loads((root/"manifest.json").read_bytes())
        check(manifest["packages"][version] == stamp and manifest["policy"] == "live",
              "candidate must be the evaluated ZIP with live calls")
        for j in manifest["jobs"]:
            key = (j["device"], j["seed"])
            check(key not in results, "duplicate trajectory")
            pair, report, session = inspect(root, j, version, stamp, None, uri)
            check(session and session not in sessions, "repeated sampler session")
            sessions.add(session)
            results[key] = (pair, report)
    check(set(results) == {(i, s) for i in range(4) for s in SEEDS["all"]}, "incomplete device coverage")
    return results


def metrics(rows):
    a = np.array([r["stages"] for r in rows])
    return dict(n=len(rows), stages=np.sqrt(np.mean(a*a, axis=0)).tolist(),
                pooled=float(np.sqrt(np.mean(a*a))), worst=float(a.max()),
                final=float(np.sqrt(np.mean([r["final"]**2 for r in rows]))),
                tokens=sum(r["tokens"] for r in rows), fallback=sum(r["fallback"] for r in rows),
                max_host_delta=max(r["max_host_delta"] for r in rows),
                actions=Counter(v for r in rows for v in r["actions"]))


def compare(a, b, keys):
    check(all(a[k][0] == b[k][0] for k in keys), "different release order or starter")
    x, y = [[group[k][1] for k in keys] for group in (a, b)]
    delta = np.array([[v["rmse"]-u["rmse"], *np.subtract(v["stages"], u["stages"])]
                      for u, v in zip(x, y, strict=True)])
    return dict(v34=metrics(x), v35=metrics(y), better=(delta < -1.e-7).sum(0).tolist(),
                worse=(delta > 1.e-7).sum(0).tolist())


if __name__ == "__main__":
    cli = ArgumentParser()
    for field in ("prev", "weights34", "weights35", "old", "new"):
        cli.add_argument(field, type=Path)
    args = cli.parse_args()
    before = collect([args.prev], "v34", args.weights34)
    after = collect([args.old, args.new], "v35", args.weights35)
    groups = {k: compare(before, after, sorted(i for i in after if i[1] in seeds)) for k, seeds in SEEDS.items()}
    groups["devices"] = [compare(before, after, sorted(i for i in after if i[0] == d)) for d in range(4)]
    print(json.dumps(groups, indent=2, allow_nan=False))
