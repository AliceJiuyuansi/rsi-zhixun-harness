"""Compare the A0 readout in v40 and v41; no official run data.

From finals, run PYTHONPATH=src OPENBLAS_NUM_THREADS=1 python training/audit_a41.py DATA/A/public
The group boundaries below are proxy holdouts in the public training set.
They do not identify verified loads, devices, severity or hidden stages.
Validation is evaluated only, never fitted. Perturbations are stress tests.
"""
from collections import defaultdict
from pathlib import Path
from random import Random
from time import process_time_ns
from types import SimpleNamespace
import sys
import numpy as np
import a_sample_v37 as sample
from baselines.data import CW_SCHEMA
from evidence import TrainingSplit, _classification
from ims_v30 import features
import signals

names = ['Normal', 'Inner', 'Ball', 'Outer']
parent = SimpleNamespace(meta=dict(profile='A', task='classification', paths=CW_SCHEMA,
                                   classes=names))


def fft(waves):
    out = np.empty((len(waves), 102))
    features(waves.copy(), out, np.empty_like(waves))
    return out


def old(train):
    mat = signals.design(train['x'], 'A', dict(relative_spectrum=True))
    mean, scale = mat.mean(0), np.maximum(mat.std(0), 1e-9)
    z = (mat-mean)/scale
    target = np.eye(4)[train['y']]
    bias = target.mean(0)
    weights = np.linalg.solve(z.T@z + 10*np.eye(z.shape[1]), z.T@(target-bias))
    head = dict(mean=mean.tolist(), scale=scale.tolist(), weights=weights.tolist(),
                bias=bias.tolist(), relative_spectrum=True)
    return dict(parent.meta, signal_v5=head)


def new(train):
    return signals.fit(parent, train, signals.PLANS['A']['A0']).meta


def probe():
    root = Path(sys.argv[1])
    ids, y, waves, digest = sample._read(root/'train.jsonl', names)
    vid, val, validation, _ = sample._read(root/'validation.jsonl', names)
    assert set(ids).isdisjoint(vid)
    x = fft(waves)
    counts = defaultdict(list)

    def fit(mask):
        idx = np.flatnonzero(mask)
        idx = idx[sample._representatives(waves[idx], y[idx])]
        train = TrainingSplit(x=x[idx], y=y[idx], sha256=digest)
        return old(train), new(train), train

    def evaluate(label, pair, query, target):
        p0, p1 = [signals.predict_head(m, query).argmax(1) for m in pair[:2]]
        counts[label].append(np.column_stack((target, p0, p1)))

    # Hold out complete ordered label cycles; output rows are never inferred
    # from class ordering, filenames or identity at training or serving.
    cycle = np.cumsum(np.r_[False, np.diff(y) < 0])
    assert np.unique(cycle).size == 2
    group = np.zeros_like(cycle)
    for c in range(2):
        for lab in range(1, 4):
            idx = np.flatnonzero((cycle == c) & (y == lab))
            group[idx[len(idx)//2:]] = 1
    for lab in range(1, 4):
        for part in range(2):
            broad = (y == lab) & (group == part)
            evaluate('half_class', fit(~broad), x[broad], y[broad])
            for c in range(2):
                narrow = broad & (cycle == c)
                evaluate('one_block', fit(~narrow), x[narrow], y[narrow])

    for c in range(2):
        hold = cycle == c
        models = fit(~hold)
        evaluate('cycle', models, x[hold], y[hold])
        data = waves[hold]
        for seed in (41, 141, 241, 341, 441):
            rng = np.random.default_rng(seed)
            for db in (24, 18, 12):
                noise = rng.standard_normal(data.shape)*data.std(1, keepdims=True)*10**(-db/20)
                evaluate('noise_'+str(db), models, fft(data+noise), y[hold])
            for keep in (.5, .75, .9):
                subset = fit((~hold) & (rng.random(len(y)) < keep))
                evaluate('subset_'+str(keep), subset, x[hold], y[hold])
            perm = rng.permutation(np.flatnonzero(hold))
            for n in (4, 16, 64):
                release = ~hold
                release[perm[:n]] = True
                evaluate('append_'+str(n), fit(release), x[~release], y[~release])
        for sign in (-1., 1.):
            q = np.fft.rfft(data-data.mean(1, keepdims=True))
            t = np.linspace(-1, 1, q.shape[1])
            for label, effect in [('tilt', t*.3), ('ripple', np.sin(12*t)*.35)]:
                modulated = np.fft.irfft(q*10**(sign*effect))
                evaluate(label, models, fft(modulated), y[hold])
            for speed in (.01, .025, .05):
                t = np.arange(1024)*(1+sign*speed)
                i = t.astype(int)
                f = t-i
                shifted = (1-f)*data[:, i % 1024]+f*data[:, (i+1) % 1024]
                evaluate('speed_'+str(speed), models, fft(shifted), y[hold])

    # Same order as the SDK shuffle. Both recordings retained the
    # initial A0 head through the five batches. Check its hard labels.
    ids = list(range(len(y)))
    Random(23).shuffle(ids)
    ids = np.asarray(ids)
    mask = np.ones(len(y), bool)
    mask[ids[-475:]] = False
    first = fit(mask)
    for i, chunk in enumerate(np.split(ids[-475:], 5)):
        evaluate(f'shuffled_{i+1}', first, x[chunk], y[chunk])

    compare = fit(np.ones(len(y), bool))
    evaluate('validation', compare, fft(validation), val)
    print('name samples v40_errors v41_errors v40_f1 v41_f1')
    for key, entries in counts.items():
        target, p0, p1 = np.concatenate(entries).T
        print(key, len(target), sum(target != p0), sum(target != p1),
              *(round(_classification(names, target, pred)['macro_f1'], 6)
                for pred in (p0,p1)))
    print('Selected:', len(compare[2]['y']))
    for method in (old, new):
        elapsed = []
        for _ in range(100):
            start = process_time_ns()
            method(compare[2])
            elapsed.append((process_time_ns()-start)*1.e-6)
        print(method.__name__, 'median_fit_cpu_ms', round(np.median(elapsed), 4))


if __name__ == '__main__':
    probe()
