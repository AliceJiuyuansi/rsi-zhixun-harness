"""Stress the A head with translated high-frequency resonances on training folds.

Retain bins 0..99 and move higher frequencies. This is a synthetic shift,
not a new device or an estimate of official performance.
"""
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from audit_a41 import sample, names, fft, new, signals, TrainingSplit


def run(data):
    _, y, waves, digest = sample._read(data/"train.jsonl", names)
    cycle = np.cumsum(np.r_[False, np.diff(y) < 0])
    assert np.unique(cycle).size == 2
    report = defaultdict(list)
    for group in (0, 1):
        train = cycle != group
        model = new(TrainingSplit(x=fft(waves[train]), y=y[train], sha256=digest))
        previous = deepcopy(model)
        del previous["signal_v5"]["orders"]["harmonics"]
        h = model["signal_v5"]
        w = waves[~train]
        fr = np.fft.rfft(w-w.mean(1, keepdims=True))
        for shift in (8, 16, 24, 32, 48, 64, 96):
            for sign in (-1, 1):
                v = np.zeros_like(fr)
                v[:, :100] = fr[:, :100]
                if sign > 0:
                    v[:, 100+shift:] = fr[:, 100:-shift]
                else:
                    v[:, 100-shift:-shift] += fr[:, 100:]
                f = fft(np.fft.irfft(v))
                old, cur = [signals.predict_head(m, f).argmax(1) for m in (previous, model)]
                z = signals.design(f, "A", h)
                base = (z-h["mean"])/h["scale"] @ h["weights"] + h["bias"]
                base += signals.mode_logits(z, **h["modes"])
                gap = np.diff(np.sort(base)[:, -2:], axis=1)[:, 0]/h["orders"]["separation"]
                rows = np.column_stack([y[~train], old, cur, base.argmax(1), gap])
                report[shift].append(rows)
                report["all"].append(rows)
    print("bins n old_err new_err fixed lost fixed_inner from_normal from_high_margin")
    for key, rows in report.items():
        label, old, cur, base, gap = np.concatenate(rows).T
        good = (old != label) & (cur == label)
        inner = good & (label == names.index("Inner"))
        print(key, len(label), (label != old).sum(), (label != cur).sum(),
              good.sum(), ((old == label) & (cur != label)).sum(), inner.sum(),
              (inner & (base == names.index("Normal"))).sum(),
              (inner & (gap >= .9)).sum())


if __name__ == "__main__":
    run(Path(sys.argv[1]))
