"""Re-audit 12 fully interactive SDK trajectories against a ver37 schedule.

No PyTRiO calls. Check identities, releases, checkpoints and sampler receipts
from disk. Count selected methods separately from enabled temporary heads.
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from bench_random_v34 import archive, bench, inspect, sampler, summary


def read(p):
    return json.loads(p.read_bytes())


def check(baseline, run):
    live = run/"extra_live"
    ref, test = (read(f/"manifest.json") for f in (baseline, live))
    assert ref["source"] == test["source"] and ref["jobs"] == test["jobs"]
    assert len(test["jobs"]) == len({j["scored"] for j in test["jobs"]}) == 12
    assert {j["seed"] for j in test["jobs"]} == {3910001, 3910037, 3910081}
    assert ref["policy"] == "fixed" and ref["actions"] == ["flight", "arrival-balance"]
    assert test["policy"] == "live"
    assert ref["packages"]["v37"] == archive("37")
    assert test["packages"]["v39"] == read(run/"config.json")["archive"] == archive("39")
    uri = sampler(run/"weights.json")
    rows, sessions = [], set()
    decisions = Counter()
    active = calls = 0
    for job in test["jobs"]:
        pair, old, _ = inspect(baseline, job, "v37", archive("37"), ref["actions"])
        other, new, session = inspect(live, job, "v39", archive("39"), None, uri)
        assert session and session not in sessions
        assert other == pair and not old["fallback"] and not new["fallback"]
        sessions.add(session)
        folder = bench.folder(live, job, "v39")
        received = bench.read(folder, "calls")
        assert len(received) == 10
        calls += len(received)
        update = bench.read(folder, "rounds")[2]
        action = update["choice"]
        review = update["results"].get(action, {}).get("review", {})
        active += bool(update["model_adopted"] and review.get("rate", {}).get("active"))
        decisions[action] += 1
        rows.append(dict(ver37=old, checked=new))

    # summary with one column avoids the legacy automatic v33 comparison.
    base, checked = [summary(rows, [name])[name] for name in ("ver37", "checked")]
    delta = np.array([[r["checked"]["rmse"]-r["ver37"]["rmse"],
                       *np.subtract(r["checked"]["stages"], r["ver37"]["stages"])] for r in rows])
    return dict(count=len(rows), calls=calls, ver37=base, checked=checked,
                better=(delta < -1.e-7).sum(0).tolist(), worse=(delta > 1.e-7).sum(0).tolist(),
                actions=decisions, active=active)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("baseline", type=Path)
    cli.add_argument("run", type=Path)
    args = cli.parse_args()
    print(json.dumps(check(args.baseline, args.run), allow_nan=False, indent=2))
