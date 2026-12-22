"""Sensor gain tests on raw held-out flights, redoing the FIR and static features.

Derive displacement directions solely from healthy source devices. Perturb
ten physical sensor channels before both the kernel and dynamic estimators.
These are synthetic disturbances, not extra machines.
"""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import json

import numpy as np

from bench_response_v38 import device_state as ds, read_dataset, windows
from bench_cold_v36 import fit_start
from bench_transient_v43 import metric
from baselines.data import decode_signal, signal_features
import flight
import life_state


def physical(g):
    # Ratios refer to adjacent compressor/turbine stages. Accumulate the
    # log increments to get the gains of the measured sensor channels.
    delta = np.zeros(18)
    delta[16] = g[0]
    delta[4:8] = np.cumsum(g[1:5])
    delta[11] = g[5]
    delta[13] = g[5]+g[6]
    delta[12] = delta[13]+g[11]
    delta[14] = g[7]
    delta[17] = g[8]
    return np.exp(delta)


def row(inp, raw, change):
    shifted = raw*change
    base = signal_features(inp, shifted)
    return np.r_[[base[k] for k in sorted(base)], flight.observe(shifted, counts=inp["sample_count"])]


def evaluate(data, tmp):
    source = data/"C/public/train.jsonl"
    cfg = json.loads((data/"C/baselines/configs/C.json").read_bytes())
    raw = source.read_bytes().splitlines(keepends=True)
    full = read_dataset(source, "regression", [], extend=True)
    results = {a: [] for a in (.25, .5, 1., 2.)}
    for d, held in enumerate(ds.sections(full["y"])):
        train_ids = np.setdiff1d(np.arange(len(raw)), held)
        parent, train = fit_start(tmp, raw, train_ids, cfg)
        model = ds.fit(parent, train, ds.COLD38["A16"])
        h = model.meta["signal_v5"]
        z = life_state._flight(h, train["x"])-h["mean"]
        sy = train["y"]
        centers = np.stack([np.median(z[g[sy[g] > .75*sy[g].max()]], axis=0)
                            for g in ds.sections(sy)])
        w = np.asarray(windows(len(held))["S1"], dtype=float)
        held, w = held[w > 0.], w[w > 0.]
        inputs = [json.loads(raw[i])["inputs"] for i in held]
        obs = [(v, decode_signal(v)) for v in inputs]
        for direction in centers-centers.mean(0):
            for amplitude in results:
                for sign in (-1., 1.):
                    factor = physical(amplitude*sign*direction)
                    x = np.vstack([row(v, s, factor) for v, s in obs])
                    # Compare the original inputs for the old readings to
                    # the new projection, including the single-gain guard.
                    y = full["y"][held]
                    legacy = h["response38"].pop("sensor43")
                    try:
                        err = metric(h, ds.project(model, x), y)
                    finally:
                        h["response38"]["sensor43"] = legacy
                    final = ds.predict(h, ds.project(model, x))-y
                    err[2], err[5] = final, np.maximum(0., final)
                    results[amplitude].append((err**2)@w)
    output = dict(columns=["v41", "v42", "v43"])
    for key, series in results.items():
        raw = np.asarray(series)
        score = np.sqrt(raw.mean(0))
        output[str(key)] = dict(n=len(series), rmse=score[:3].tolist(),
                                over_rmse=score[3:].tolist(),
                                worst=np.sqrt(raw[:, :3].max(0)).tolist())
    return output


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    with TemporaryDirectory() as tmp:
        print(json.dumps(evaluate(cli.parse_args().data, Path(tmp)), indent=2, allow_nan=False))
