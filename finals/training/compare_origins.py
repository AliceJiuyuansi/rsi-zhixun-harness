"""Summarize 25-point C replays from a matched pair of release archives."""
from pathlib import Path
import argparse
import json
import numpy as np


def load(root, version, offset):
    path = root / f"engine-{version}-{offset}.jsonl"
    checksums = (Path(__file__).resolve().parents[1] / "SHA256SUMS").read_text().splitlines()
    panel = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if (f"{row['sha256']}  lora_ver{version}.zip" not in checksums
                or row["skip"] != float(offset) or row["action"] != "A7"):
            raise ValueError(f"inconsistent replay metadata in {path}")
        if row["schedule"] == 0:
            continue
        key = (row["fold"], row["schedule"], row["offset"])
        if key in panel or row["count"] != 25 or len(row["rmse"]) != 5:
            raise ValueError(f"invalid schedule in {path}")
        panel[key] = row["rmse"]
    expected = {(i, j, max(j-2, 0) % 5) for i in range(4) for j in range(1, 22)}
    if set(panel) != expected:
        raise ValueError(f"expected all four engines and 21 schedules in {path}")
    values = np.array([panel[k] for k in sorted(panel)])
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("invalid RMSE")
    return values


def summarize(batches):
    def metrics(t):
        def rms(x):
            return float(np.sqrt(np.mean(x**2)))
        return dict(s1=rms(t[:, 0]), s2=rms(t[:, 1]), early=rms(t[:, :2]),
                    overall=rms(t), worst=float(t.max()))
    old, new = np.concatenate(batches, axis=1)
    delta = np.sum(new[:, :2]**2 - old[:, :2]**2, axis=1)
    return dict(n=len(old), v11=metrics(old), v12=metrics(new),
                better=int((delta < -1e-9).sum()), worse=int((delta > 1e-9).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", type=Path)
    args = parser.parse_args()
    batches = []
    for skip in ("0", ".1", ".2", ".3", ".4"):
        batches.append(np.stack([load(args.logs, v, skip) for v in (11, 12)]))
        print(json.dumps(dict(skip=skip, **summarize(batches[-1:]))))
    print(json.dumps(dict(skip="all", **summarize(batches))))
