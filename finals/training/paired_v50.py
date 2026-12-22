"""Compare identical T01 and v50 public windows using reference flags only."""
from argparse import ArgumentParser
import json
from pathlib import Path
import numpy as np


def compare(old, new):
    keys = lambda rows: [(r["key"], r["pos"]) for r in rows]
    assert keys(old) == keys(new) and old
    errors = np.array([[r["error"][0][:5] for r in rows] for rows in (old, new)])
    assert np.isfinite(errors).all()
    loss = (errors**2).mean(axis=2)
    active = np.array([r["interval"] and r["active"] for r in old])
    short = np.array([r["short"] for r in old])
    weak = np.array([r["weak"] > .5 for r in old])
    limited = np.array([r["gain"] < 1. for r in old])
    changed = abs(errors[1]-errors[0]) > 1.e-7
    assert not changed[~active].any()
    result = {}
    groups = dict(all=np.ones(len(old), bool), interval=active, weak=active & weak,
                  short=active & short, weak_short=active & short & weak,
                  limited=active & limited, weak_short_limited=active & weak & short & limited)
    for name, mask in groups.items():
        if not mask.any():
            continue
        e = loss[:, mask]
        n = int(mask.sum())
        keys_in = [r["key"] for r, keep in zip(old, mask) if keep]
        result[name] = dict(n=n, devices=len(set(k[0] for k in keys_in)),
                            schedules=len(set((k[0], k[3]) for k in keys_in)),
                            changed=int(changed[mask].sum()),
                            rmse=np.sqrt(e.mean(1)).round(6).tolist(),
                            worst=np.sqrt(e.max(1)).round(6).tolist(),
                            tail=np.sqrt(np.sort(e)[:, -int(np.ceil(n*.1)):].mean(1)).round(6).tolist(),
                            wins=int((e[1]+1.e-8 < e[0]).sum()), losses=int((e[0]+1.e-8 < e[1]).sum()))
    return result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("reference", type=Path)
    cli.add_argument("candidate", type=Path)
    args = cli.parse_args()
    print(json.dumps(compare(json.loads(args.reference.read_bytes()),
                             json.loads(args.candidate.read_bytes())), indent=2))
