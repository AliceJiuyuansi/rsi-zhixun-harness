"""Check paired C ablations by seed and report all single-device schedules."""
import argparse
import json
from pathlib import Path

import numpy as np


def collect(path, disabled):
    rows = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if (r["version"] != "lora_ver23" or r["without_scale"] != disabled
                or r["pair"] in rows or disabled and r["scales"]):
            raise ValueError("wrong or duplicate ablation")
        rows[r["pair"]] = r
    if len(rows) != 120 or sum(v["group"] == "single" for v in rows.values()) != 48:
        raise ValueError("expected 120 block schedules including 48 single-device runs")
    return rows


def compare(folder, seeds):
    rows, changes = [], []
    if len(set(seeds)) != len(seeds):
        raise ValueError("duplicate seed")
    for seed in seeds:
        on = collect(folder/f"{seed}-on.jsonl", False)
        off = collect(folder/f"{seed}-off.jsonl", True)
        if on.keys() != off.keys():
            raise ValueError("unmatched schedules")
        for k, r in on.items():
            a, b = off[k], r
            if a["seed"] != seed or a["sha256"] != b["sha256"] or b["seed"] != seed:
                raise ValueError("different archives or seeds")
            first = min((s["after"] for s in r["scales"]), default=5)
            if not np.allclose(a["rmse"][:first], b["rmse"][:first], rtol=0., atol=1.e-7):
                raise ValueError("unexplained divergence before first scale")
            if r["group"] != "single":
                continue
            rows.append([a["rmse"], b["rmse"]])
            if first < 5:
                changes.append([a["rmse"][first], b["rmse"][first]])
    e = np.asarray(rows)
    c = np.asarray(changes).reshape(-1, 2)
    return dict(seeds=seeds, schedules=len(rows), affected=len(c),
                stages_off_on=np.sqrt((e**2).mean(0)).tolist(),
                pooled_off_on=np.sqrt((e**2).mean((0, 2))).tolist(),
                first_affected_off_on=np.sqrt((c**2).mean(0)).tolist() if len(c) else None,
                wins=int((c[:, 0] > c[:, 1]).sum()), losses=int((c[:, 0] < c[:, 1]).sum()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("seeds", nargs="+", type=int)
    args = cli.parse_args()
    print(json.dumps(compare(args.folder, args.seeds), indent=2, allow_nan=False))
