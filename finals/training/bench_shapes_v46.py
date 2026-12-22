"""A-only alternate proxy folds. No file-order or validation features.

From finals run python training/bench_shapes_v46.py DATA/A/public.
A within-label principal direction defines a fold, never model inputs.
The tests reuse public training rows. Counts overlap across combinations.
"""
from argparse import ArgumentParser
from copy import deepcopy
from itertools import product
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from audit_a41 import sample, names, fft, parent, signals, TrainingSplit
from evidence import _classification


def partition(features, y):
    part = np.zeros(len(y), int)
    for c in range(len(names)):
        mask = np.flatnonzero(y == c)
        u = features[mask] - features[mask].mean(0)
        scores = u@np.linalg.svd(u, full_matrices=False)[2][0]
        part[mask[np.argsort(scores)[len(scores)//2:]]] = 1
    return part


def fold_metrics(x, y, digest, part, spec):
    counts = np.zeros((3, len(names)), int)
    f1, shifts = [], []
    for groups in product((0, 1), repeat=len(names)):
        hold = part == np.asarray(groups)[y]
        lab = y[hold]
        fit = TrainingSplit(x=x[~hold], y=y[~hold], sha256=digest)
        m = signals.fit(parent, fit, signals.PLANS["A"][spec]).meta
        old = deepcopy(m)
        old["signal_v5"]["orders"].pop("harmonics")
        q0, q1 = [signals.predict_head(meta, x[hold]).argmax(1) for meta in (old, m)]
        f1.append([_classification(names, lab, q)["macro_f1"] for q in (q0, q1)])
        counts[0] += np.bincount(lab, minlength=len(names))
        counts[1] += np.bincount(lab[lab != q0], minlength=len(names))
        counts[2] += np.bincount(lab[lab != q1], minlength=len(names))
        shifts.append([((lab != u) & (lab == v)).sum() for u, v in ((q0, q1), (q1, q0))])
    return f1, shifts, counts


def run(data):
    _, y, waves, digest = sample._read(data/"train.jsonl", names)
    x = fft(waves)
    features = signals.design(x, "A", dict(relative_spectrum=True))
    for dim, f in (("all", features), ("resonance", features[:, :64]),
                   ("envelope", features[:, 64:]), ("joint", features[:, ::2])):
        part = partition(f, y)
        for spec in ("A0", "A2", "A7"):
            f1, shifts, counts = fold_metrics(x, y, digest, part, spec)
            print(dim, spec, "minF1", np.min(f1, axis=0), "meanF1", np.mean(f1, axis=0),
                  "improved, regressed", np.sum(shifts, axis=0),
                  "worst_loss", max(a[0]-a[1] for a in f1),
                  "total,errors_v45,v46", counts.tolist())


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    run(cli.parse_args().data)
