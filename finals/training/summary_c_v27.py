"""Summarize matched SDK C trajectories and train-only random schedules."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from robust_v21 import ROOT, pair_key, summarize


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def paired_diagnostics(left, right):
    """Descriptive only. Do not use observed errors for routing or fitting."""
    a, b = (np.asarray([r["rmse"] for r in rows]) for rows in (left, right))
    bias = np.asarray([[r["bias"][0] for r in rows] for rows in (left, right)])
    delta = b-a
    change = np.abs(delta) > 1.e-7
    same = np.asarray([x["adopted_after"] == y["adopted_after"]
                       for x, y in zip(left, right, strict=True)])
    early = np.asarray([1 in x["adopted_after"] and 1 in y["adopted_after"]
                        for x, y in zip(left, right, strict=True)])
    return dict(n=len(left), bias_s1=bias.mean(1).tolist(),
                improved=(delta < -1.e-7).sum(0).tolist(), worse=(delta > 1.e-7).sum(0).tolist(),
                first_update_both=int(early.sum()),
                changed_after_first_update=int(change[early, 1:].any(axis=1).sum()),
                different_adoption=int((~same).sum()),
                changed_after_s1=int(change[:, 1:].any(axis=1).sum()))


def report(folder, seeds, versions=(26, 27), comparisons=("A5:A5", "A7:A7")):
    def read(name):
        return json.loads((folder/name).read_text())

    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("provide unique seeds")
    if len(versions) != 2 or versions[0] == versions[1]:
        raise ValueError("provide two distinct versions")
    hashes = {i: sha256((ROOT/f"dist/lora_ver{i}.zip").read_bytes()).hexdigest() for i in versions}
    actions = {}
    for comparison in comparisons:
        reference, action = comparison.split(":")
        choices = dict(zip(versions, (reference, action), strict=True))
        if action in actions or any(a not in ("A5", "A7", "A3", "A4", "A6") for a in choices.values()):
            raise ValueError("use valid actions with distinct target keys")
        if any(a == "A6" and v != 30 for v, a in choices.items()):
            raise ValueError("dynamic requires v30")
        if any(a in ("A3", "A4") and v not in (29, 30) for v, a in choices.items()):
            raise ValueError("pulse and range require v29 or newer")
        sdk, cpu, size = {}, {i: [] for i in versions}, {i: [] for i in versions}
        for window in ("sparse", "early", "middle", "late"):
            name = f"{action}-{window}"
            scores = read(f"{name}/paired.json")
            sdk[window] = {}
            for v in versions:
                rec = scores[f"v{v}"]
                assert rec["action"] == choices[v] and rec["update"] == "A7"
                for i in range(4):
                    fold = folder/name/f"v{v}-{i}"
                    assert (fold/"zip.sha256").read_text().strip() == hashes[v]
                    run = rows(fold/"rounds.jsonl")
                    assert len(run) == 10 and all(r["state_saved"] and not r["fallback_reason"] for r in run)
                    cpu[v].append(sum(r["cpu"] for r in run))
                    size[v].append(sum(r["state_bytes"] for r in run))
                sdk[window][v] = dict(rec)
        stress = {}
        for v in versions:
            obs = []
            for seed in seeds:
                items = rows(folder/f"{choices[v]}-{seed}-{v}.jsonl")
                assert len(items) == 120
                assert all(r["version"] == f"lora_ver{v}" and r["sha256"] == hashes[v] and
                           r["action"] == choices[v] and r["seed"] == seed for r in items)
                obs.extend(items)
            pairs = [pair_key(r, reference) for r in obs]
            assert len(pairs) == len(set(pairs))
            if v == versions[0]:
                ref, prior = pairs, obs
            elif pairs != ref:
                raise ValueError("unpaired random schedules")
            stress[v] = {g: summarize([r for r in obs if r["group"] == g]) for g in ("single", "mixed")}
        outcomes = {g: paired_diagnostics([r for r in prior if r["group"] == g],
                                         [r for r in obs if r["group"] == g])
                    for g in ("single", "mixed")}
        validation = {}
        for v in versions:
            q = read(f"full-{v}-{choices[v]}.json")
            assert q["sha256"] == hashes[v] and q["action"] == choices[v]
            (r,) = q["results"]
            assert r["excluded"] is None and r["accepted"]
            validation[v] = r
        for field in ("train", "validation"):
            assert validation[versions[0]][field] == validation[versions[1]][field]
        actions[action] = dict(choices=choices, sdk=sdk, blocks=stress, validation=validation, paired=outcomes,
                               cpu_per_trace={k: float(np.mean(t)) for k, t in cpu.items()},
                               cumulative_state_bytes={k: float(np.mean(t)) for k, t in size.items()})
    return dict(seeds=seeds, archives=hashes, actions=actions)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--versions", type=int, choices=(26, 27, 28, 29, 30), nargs=2, default=(26, 27))
    cli.add_argument("--pairs", nargs="+", default=["A5:A5", "A7:A7"],
                     help="REF:NEW cold choices, e.g. A5:A3 A7:A4. Name SDK folders by NEW action.")
    cli.add_argument("--seeds", type=int, nargs="+", default=[62361, 62362, 270331, 270332])
    args = cli.parse_args()
    print(json.dumps(report(args.folder, args.seeds, args.versions, args.pairs), allow_nan=False, indent=2))
