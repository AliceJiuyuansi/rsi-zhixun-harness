"""Summarize matched SDK C trajectories and train-only random schedules for ver27."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from robust_v21 import ROOT, summarize


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def report(folder, seeds):
    def read(name):
        return json.loads((folder/name).read_text())

    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("provide unique seeds")
    versions = (26, 27)
    hashes = {i: sha256((ROOT/f"dist/lora_ver{i}.zip").read_bytes()).hexdigest() for i in versions}
    actions = {}
    for action in ("A5", "A7"):
        sdk, cpu, size = {}, {i: [] for i in versions}, {i: [] for i in versions}
        for window in ("sparse", "early", "middle", "late"):
            name = f"{action}-{window}"
            scores = read(f"{name}/paired.json")
            sdk[window] = {}
            for v in versions:
                rec = scores[f"v{v}"]
                assert rec["action"] == action and rec["update"] == "A7"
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
                items = rows(folder/f"{action}-{seed}-{v}.jsonl")
                assert len(items) == 120
                assert all(r["version"] == f"lora_ver{v}" and r["sha256"] == hashes[v] and
                           r["action"] == action and r["seed"] == seed for r in items)
                obs.extend(items)
            pairs = [r["pair"] for r in obs]
            assert len(pairs) == len(set(pairs))
            if v == 26:
                ref = pairs
            elif pairs != ref:
                raise ValueError("unpaired random schedules")
            stress[v] = {g: summarize([r for r in obs if r["group"] == g]) for g in ("single", "mixed")}
        validation = {}
        for v in versions:
            q = read(f"full-{v}-{action}.json")
            assert q["sha256"] == hashes[v] and q["action"] == action
            (r,) = q["results"]
            assert r["excluded"] is None and r["accepted"]
            validation[v] = r
        for field in ("train", "validation"):
            assert validation[26][field] == validation[27][field]
        actions[action] = dict(sdk=sdk, blocks=stress, validation=validation,
                               cpu_per_trace={k: float(np.mean(t)) for k, t in cpu.items()},
                               cumulative_state_bytes={k: float(np.mean(t)) for k, t in size.items()})
    return dict(seeds=seeds, archives=hashes, actions=actions)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--seeds", type=int, nargs="+", default=[62361, 62362, 270331, 270332])
    args = cli.parse_args()
    print(json.dumps(report(args.folder, args.seeds), allow_nan=False, indent=2))
