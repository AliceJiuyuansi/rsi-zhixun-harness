"""A train-only sensitivity to random sensor gain, phase, speed and noise.

Learn on one ordered training block, hold out the other. Each perturbation
is independent of the diagnosis. No hidden or public validation rows enter
any calculation. The same signals recur with different sensor responses.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from audit_a41 import names, new, sample, signals, TrainingSplit
from ims_v30 import features


def readout(raw):
    out = np.empty((len(raw), 102+signals.BURST))
    for i in range(0, len(raw), 64):
        batch = raw[i:i+64].copy()
        features(batch, out[i:i+64], np.empty_like(batch))
    return out


def stress(wave, rng, repeat):
    raw = np.fft.rfft(wave-wave.mean(1, keepdims=True))
    bins = np.arange(raw.shape[1])
    for _ in range(repeat):
        gain, phase = [np.interp(bins, np.linspace(0., bins[-1], 17), v)
                       for v in rng.normal(size=(2, 17))]
        for level in (.25, .5, 1.):
            altered = np.fft.irfft(raw*np.exp(level*(gain+1j*phase)))
            yield "channel_"+str(level), altered
            time = np.arange(1024)*(1.+rng.uniform(-.035, .035))
            k = np.floor(time).astype(int)
            frac = time-k
            shifted = altered[:, k % 1024]*(1.-frac)+altered[:, (k+1) % 1024]*frac
            noise = rng.standard_normal(wave.shape)*shifted.std(1, keepdims=True)*.1
            yield "mixed_"+str(level), shifted+noise


def check(data, seed, repeat):
    _, labels, wave, digest = sample._read(data/"train.jsonl", names)
    block = np.cumsum(np.r_[False, np.diff(labels) < 0])
    assert np.array_equal(np.unique(block), [0, 1])
    reports = defaultdict(Counter)
    for fold in (0, 1):
        train = block != fold
        meta = new(TrainingSplit(x=readout(wave[train]), y=labels[train], sha256=digest))
        old = deepcopy(meta)
        old["signal_v5"]["orders"].pop("burst47")
        y = labels[~train]
        rng = np.random.default_rng(seed+fold)
        for key, values in stress(wave[~train], rng, repeat):
            x = readout(values)
            prev, pred = [signals.predict_head(m, x).argmax(1) for m in (old, meta)]
            for label in (key, key.split("_")[0]):
                reports[label].update(
                    n=len(y), outer=int(np.sum(y == names.index("Outer"))),
                    before=int(np.sum(prev != y)), after=int(np.sum(pred != y)),
                    inner_as_outer=int(np.sum((y == names.index("Inner")) & (prev == names.index("Outer")))),
                    fixed=int(np.sum((prev != y) & (pred == y))),
                    lost=int(np.sum((prev == y) & (pred != y))))
    return reports


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path, help="v4 A/public directory")
    cli.add_argument("--seed", type=int, default=4210073)
    cli.add_argument("--repeat", type=int, default=8)
    print(json.dumps(check(**vars(cli.parse_args())), indent=2, sort_keys=True))
