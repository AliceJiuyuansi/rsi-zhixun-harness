"""A transfer-function stress tests on public training fold holdouts.

Run from finals with OPENBLAS_NUM_THREADS=1 python training/bench_transfer_v47.py DATA/A/public
Each acquisition block is held out as a unit. Label-order segments define
proxy folds and synthetic perturbations only, never an input to the model.
The class-dependent filter is an adversarial test, not a hidden score estimate.
"""
from collections import defaultdict
from copy import deepcopy
from itertools import product
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from audit_a41 import sample, names, signals, TrainingSplit, new
from ims_v30 import features
from bench_shapes_v46 import partition
from evidence import _classification


def fft(waves):
    out = np.empty((len(waves), 102+signals.BURST))
    for start in range(0, len(waves), 32):
        x = waves[start:start+32].copy()
        features(x, out[start:start+32], np.empty_like(x))
    return out


def run(data):
    _, y, waves, digest = sample._read(data/"train.jsonl", names)
    x = fft(waves)
    cycle = np.cumsum(np.r_[False, np.diff(y) < 0])
    group = np.zeros_like(cycle)
    assert np.array_equal(np.unique(cycle), [0, 1])
    for c in (0, 1):
        for lab in range(1, 4):
            idx = np.flatnonzero((cycle == c) & (y == lab))
            group[idx[len(idx)//2:]] = 1
    report = defaultdict(list)
    f1 = defaultdict(list)

    def fit(train):
        model = new(TrainingSplit(x=x[train], y=y[train], sha256=digest))
        previous = deepcopy(model)
        previous["signal_v5"]["orders"].pop("burst47", None)
        return previous, model

    def test(name, pair, z, target):
        preds = [signals.predict_head(m, z).argmax(1) for m in pair]
        report[name].append(np.column_stack((target, *preds)))
        f1[name].append([_classification(names, target, p)["macro_f1"] for p in preds])

    for c in (0, 1):
        hold = cycle == c
        pair = fit(~hold)
        test("clean", pair, x[hold], y[hold])
        a = waves[hold]
        for db in (24, 12):
            rng = np.random.default_rng(1+c)
            noise = rng.normal(size=a.shape)*a.std(1, keepdims=True)*10**(-db/20)
            test("noise"+str(db), pair, fft(a+noise), y[hold])
        for speed in (.95, 1.05, .99, 1.01):
            t = np.arange(1024)*speed
            i = t.astype(int)
            f = t-i
            v = (1.-f)*a[:, i % 1024]+f*a[:, (i+1) % 1024]
            test("speed"+str(speed), pair, fft(v), y[hold])
        # Approximate an altered transmission path. Taper frequencies
        # between the 64 original power bands, keeping waveform RMS fixed.
        for k in (1, 3):
            i = hold & (y == k)
            a = waves[i]
            z = np.fft.rfft(a-a.mean(1, keepdims=True))
            ratios = []
            for u in (0, 1):
                train = ~hold & (group == u)
                ratios.append(np.median(x[train & (y == 4-k), -96:-32], axis=0)
                              - np.median(x[train & (y == k), -96:-32], axis=0))
            change = np.stack(ratios)[group[i]]
            change -= change.mean(1, keepdims=True)
            change = np.array([np.interp(np.arange(513), np.arange(64)*8+4.5, v) for v in change])
            for strength in (.5, .8, 1.):
                v = np.fft.irfft(z*np.exp(change*strength*.5))
                v *= a.std(1, keepdims=True)/v.std(1, keepdims=True)
                test("transfer"+str(strength), pair, fft(v), y[i])

    for lab in range(1, 4):
        for mode in range(2):
            hold = (group == mode) & (y == lab)
            test("unseen"+names[lab], fit(~hold), x[hold], y[hold])
    for choices in product((0, 1), repeat=3):
        hold = np.where(y == 0, cycle == 1, group != np.array([0, *choices])[y])
        test("mixed", fit(~hold), x[hold], y[hold])
    design = signals.design(x, "A", dict(relative_spectrum=True))
    for label, values in (("all", design), ("resonance", design[:, :64]),
                          ("envelope", design[:, 64:]), ("joint", design[:, ::2])):
        p = partition(values, y)
        for choices in product((0, 1), repeat=4):
            hold = p == np.array(choices)[y]
            test(label, fit(~hold), x[hold], y[hold])
    print("case rows errors46 errors47 inner_as_outer46 inner_as_outer47 fixed lost")
    for key, arrays in report.items():
        truth, old, cur = np.vstack(arrays).T
        wrong, current = truth != old, truth != cur
        print(key, len(truth), wrong.sum(), current.sum(),
              ((truth == 1) & (old == 3)).sum(), ((truth == 1) & (cur == 3)).sum(),
              (wrong & ~current).sum(), (~wrong & current).sum())
        if key in ("mixed", "all", "envelope", "joint", "resonance"):
            print(key, "min_f1", np.min(f1[key], axis=0), "mean_f1", np.mean(f1[key], axis=0))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
