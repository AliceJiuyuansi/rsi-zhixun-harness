"""Secondary test on new signals and independent training seeds, after model choice."""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from audit_a41 import TrainingSplit, fft, names, new, old, sample, signals
from evidence import _classification


def verify():
    ids, y, waves, digest = sample._read(Path(sys.argv[1])/'train.jsonl', names)
    x = fft(waves)
    cycle = np.cumsum(np.r_[False, np.diff(y) < 0])
    rows = defaultdict(list)

    def trial(name, target, pairs, features):
        a, b = [signals.predict_head(model, features).argmax(1) for model in pairs]
        rows[name].append(np.column_stack((target, a, b)))

    def models(mask):
        full = np.flatnonzero(mask)
        idx = full[sample._representatives(waves[full], y[full])]
        train = TrainingSplit(x=x[idx], y=y[idx], sha256=digest)
        return old(train), new(train)

    for c in (0, 1):
        hold = cycle == c
        subj = waves[hold]
        pair = models(~hold)
        rng = np.random.default_rng(842100+c)
        for n in range(16):
            drop = (~hold) & (rng.random(len(y)) < .65)
            trial('sparse', y[hold], models(drop), x[hold])
            order = rng.permutation(np.flatnonzero(hold))
            source = ~hold
            source[order[:8]] = True
            trial('append', y[~source], models(source), x[~source])
        # Simulate a low-frequency background or lost samples on the held-out side.
        data = subj - subj.mean(axis=1, keepdims=True)
        scale = data.std(1, keepdims=True)
        background = rng.normal(size=subj.shape)
        roll = np.cumsum(background, axis=1)
        roll -= roll.mean(1, keepdims=True)
        roll /= roll.std(1, keepdims=True)
        trial('brown_noise', y[hold], pair, fft(data + .3*scale*roll))
        for p in (.002,.01):
            perturbed = np.where(rng.random(subj.shape)<p, 0., data)
            trial('lost_'+str(p), y[hold], pair, fft(perturbed))
        # Smooth speed variability, distinct from the linear resampling used for selection.
        t = np.arange(1024)
        for n in range(6):
            phase = rng.uniform(0, 2*np.pi)
            step = t+2*np.sin(t*2*np.pi/1024+phase)
            lo = np.floor(step).astype(int)
            f = step-lo
            wav = data[:, lo%1024]*(1-f) + data[:,(lo+1)%1024]*f
            trial('speed_variation', y[hold], pair, fft(wav))
        # Sensor phase and frequency response changes.
        q = np.fft.rfft(data)
        for n in range(6):
            coeff = np.interp(np.arange(q.shape[1]), np.linspace(0, q.shape[1]-1, 10),
                              rng.normal(scale=.25,size=10))
            trial('smooth_filter', y[hold], pair, fft(np.fft.irfft(q*np.exp(coeff))))
    print('name samples v40_errors v41_errors v40_f1 v41_f1')
    for key, entries in rows.items():
        target, a, b = np.concatenate(entries).T
        print(key, len(target), sum(target != a), sum(target != b),
              *(round(_classification(names, target, pred)['macro_f1'], 6)
                for pred in (a,b)))

if __name__ == '__main__':
    verify()
