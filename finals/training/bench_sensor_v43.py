"""Raw sensor sensitivity at launch, using one fitted model per held engine.

Run unchanged on each checkout. Perturb one transducer at a time before
feature extraction. No synthetic rows enter fitting or model selection.
The separate public validation engine is evaluation-only.
"""
from argparse import ArgumentParser
from collections import defaultdict
import base64
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench_cold_v36 import fit_start
from bench_response_v38 import device_state as state, read_dataset
from baselines.data import decode_signal, flatten
import distill_v32

# Symmetric sensitivity probes, not estimated calibration tolerances.
SENSORS = (4, 5, 6, 7, 11, 12, 13, 14, 16, 17)


def score(model, x, y):
    head = model.meta["signal_v5"]
    profile = distill_v32.validation(model, x)
    return state.predict(head, profile)-y


def trials(path, tmp, magnitude):
    if not 0. < magnitude < .01:
        raise ValueError("expected fractional gain deviation below one percent")
    cfg = json.loads((path/"C/baselines/configs/C.json").read_bytes())
    src = path/"C/public/train.jsonl"
    check = src.with_name("validation.jsonl")
    raw = src.read_bytes().splitlines(keepends=True)
    full, val = (read_dataset(f, "regression", [], extend=True) for f in (src, check))
    assert set(full["ids"]).isdisjoint(val["ids"])
    rows = defaultdict(list)
    units = state.sections(full["y"])
    for d, held in enumerate([*units, None]):
        public = held is None
        include = np.arange(len(raw))
        if not public:
            include = np.setdiff1d(include, held)
        parent, train = fit_start(tmp, raw, include, cfg)
        model = state.fit(parent, train, state.COLD38["A16"])
        data = val if public else full
        sample = np.arange(len(val["y"])) if public else held
        ids = sample[:max(5, len(sample)//5)]
        x, y = data["x"][ids], data["y"][ids]
        group = "validation" if public else "held"
        base = score(model, x, y)
        rows[group+"_unmodified"].append(base)
        source = check.read_bytes().splitlines() if public else raw
        inputs = [json.loads(source[i])["inputs"] for i in ids]
        signals = [decode_signal(a) for a in inputs]
        for col in SENSORS:
            for delta in (-magnitude, magnitude):
                affected = x.copy()
                for j, (a, s) in enumerate(zip(inputs, signals)):
                    z = s.copy()
                    z[:, col] *= 1.+delta
                    packed = base64.b64encode(z.astype("<f8", copy=False)).decode("ascii")
                    _, affected[j] = flatten(dict(a, flight_f64le=packed), extend=True)
                err = score(model, affected, y)
                # Include the deferred-FIR single-flight path in each trial.
                online = distill_v32.predict(model, dict(a, flight_f64le=packed))
                np.testing.assert_allclose(online, err[-1]+y[-1], rtol=0., atol=1.e-7)
                rows[group+"_sensor"].append(err)
                rows[group+"_change"].append(err-base)
    return {name: summarize(group) for name, group in rows.items()}


def summarize(group):
    e = np.concatenate(group)
    block = [float(np.sqrt(np.mean(a*a))) for a in group]
    return dict(groups=len(group), samples=len(e), rmse=float(np.sqrt(np.mean(e*e))),
                bias=float(e.mean()), upper=float(np.sqrt(np.mean(np.maximum(e, 0.)**2))),
                worst=max(block), p95=float(np.quantile(abs(e), .95)))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("--gain", type=float, default=.001)
    args = cli.parse_args()
    with TemporaryDirectory() as tmp:
        print(json.dumps(trials(args.data, Path(tmp), args.gain), indent=2, allow_nan=False))
