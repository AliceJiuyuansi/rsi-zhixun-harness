"""Check the carrier rule on healthy A signals split by acquisition block.

Predictions use all available training rows. The acquisition block is for
holdouts only and is never a model input. See verify_races_v46 for ZIP parity.
"""
from argparse import ArgumentParser
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from audit_a41 import sample, names, fft, new, TrainingSplit, signals


def run(data):
    _, y, waves, digest = sample._read(data/"train.jsonl", names)
    block = np.cumsum(np.r_[False, np.diff(y) < 0])
    assert np.array_equal(np.unique(block), [0, 1])
    report = defaultdict(list)

    def fit(use):
        model = new(TrainingSplit(x=fft(waves[use]), y=y[use], sha256=digest))
        previous = deepcopy(model)
        del previous["signal_v5"]["orders"]["harmonics"]
        return previous, model

    def test(name, pair, data):
        features = fft(data)
        predictions = [signals.predict_head(model, features).argmax(1) for model in pair]
        report[name].append(np.stack(predictions, axis=1))

    normal = names.index("Normal")
    for group in (0, 1):
        pair = fit(block != group)
        healthy = waves[(block == group) & (y == normal)]
        test("clean", pair, healthy)
        rng = np.random.default_rng(4409+group)
        for snr in (6, 12, 18):
            noise = rng.normal(size=healthy.shape)*healthy.std(1, keepdims=True)*10**(-snr/20)
            test("white"+str(snr), pair, healthy+noise)
        n = healthy.shape[1]
        for rate in (.95, .975, .99, 1.01, 1.025, 1.05):
            t = np.arange(n)*rate
            k = t.astype(int)
            r = t-k
            warped = healthy[:, k % n]*(1-r)+healthy[:, (k+1) % n]*r
            test("speed"+str(abs(round(rate-1, 3))), pair, warped)
        for scale in (5, 12, 25):
            impact = healthy.copy()
            impact[np.arange(len(healthy)), rng.integers(0, n, size=len(healthy))] += scale*healthy.std(1)
            test("shock"+str(scale), pair, impact)

    _, labels, check, _ = sample._read(data/"validation.jsonl", names)
    test("validation", fit(np.ones_like(y, bool)), check[labels == normal])
    for name, rows in report.items():
        pred = np.concatenate(rows)
        print(name, len(pred), np.sum(pred != normal, axis=0))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    run(cli.parse_args().data)
