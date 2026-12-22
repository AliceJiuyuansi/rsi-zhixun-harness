"""Launch only, with public training equipment held out in turn.

Run from finals. Compare v41, v43 and v44 on identical releases.
Wins and losses use v41 as the reference. over_rmse zeros negative errors.
Use deployment projections on real flights, exact projections for offsets.
No validation data, target device labels, or cloud calls enter fitting.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench_update_v39 import SEEDS, bench
from bench_response_v38 import device_state as ds, read_dataset, windows
from bench_cold_v36 import fit_start
from copy import deepcopy
import distill_v32
import life_state
import censor_v40

EXTRA = (3910001, 3910037, 3910081)


def metric(h, p, y):
    head = {k:v for k,v in h.items() if k != "response38"}
    base = ds.predict(head, p[:, :19])
    err = np.vstack([readout(h, p, base)-y for readout in (censor_v40.consensus, censor_v40.transient43, censor_v40.cold)])
    return np.vstack((err, np.maximum(0., err)))


def evaluate(data, tmp):
    cfg = json.loads((data/"C/baselines/configs/C.json").read_bytes())
    source = data/"C/public/train.jsonl"
    raw = source.read_bytes().splitlines(keepends=True)
    full = read_dataset(source, "regression", [], extend=True)
    results = {s:[] for s in ("ordinary", "shifted", "fixed", "paired", "extra", "development", "repeat", "fresh", "weak", "strong", "reweight", "replay4", "replay4weak", "replay4strong")}
    test = SEEDS+EXTRA+tuple(range(915000, 916000))+tuple(range(7200000, 7200500))+tuple(range(41200000, 41201000))
    for d, held in enumerate(ds.sections(full["y"])):
        parent, train = fit_start(tmp, raw, np.setdiff1d(np.arange(len(raw)), held), cfg)
        model = ds.fit(parent, train, ds.COLD38["A16"])
        h = model.meta["signal_v5"]
        x, y = full["x"][held], full["y"][held]
        p = distill_v32.validation(model, x)
        err = metric(h, p, y)
        for key, ids in bench.plans(len(y), d, test):
            if not key.isdigit():
                group = "fixed"
            elif int(key) in SEEDS:
                group = "paired"
            elif int(key) in EXTRA:
                group = "extra"
            else:
                group = "development" if int(key) < 1000000 else ("repeat" if int(key) < 10000000 else "fresh")
            results[group].append((d, (err[:, ids[:5]]**2).mean(1)))

        # Vary one source's vote without introducing any target labels.
        # This is a sensitivity test, not another independently fitted fleet.
        for i in range(len(h["profiles"])):
            counterfactual = deepcopy(model)
            alt = counterfactual.meta["signal_v5"]
            for field in (alt["profiles"], alt["curves"], alt["life"]["curve"]):
                field.append(deepcopy(field[i]))
            life = np.asarray(alt["profiles"])[:, 4]
            alt.update(typical=float(life.mean()), scatter=float(life.std(ddof=1)))
            err = metric(alt, ds.project(counterfactual, x), y)
            results["reweight"].append((d, (err**2)@np.asarray(windows(len(y))["S1"], dtype=float)))

        z = life_state._flight(h, train["x"])-h["mean"]
        sy = train["y"]
        centers = np.stack([np.median(z[g[sy[g] > .75*sy[g].max()]], axis=0)
                            for g in ds.sections(sy)])
        w = np.asarray(windows(len(y))["S1"], dtype=float)
        shifts = [np.zeros(12)]+[a*v for v in centers-centers.mean(0) for a in (-2, -1, 1, 2)]
        for j, shift in enumerate(shifts):
            moved = x.copy()
            for offset in (73, 140, 207):
                moved[:, offset:offset+12] += shift
            err = metric(h, ds.project(model, moved), y)
            results["shifted" if j else "ordinary"].append((d, (err**2)@w))
            if j:
                results["weak" if (j-1)%4 in (1, 2) else "strong"].append((d, (err**2)@w))

    # Within-source diagnostic only. Scores above come exclusively from
    # equipment that was absent from its fold's fit.
    parent, train = fit_start(tmp, raw, np.arange(len(raw)), cfg)
    model = ds.fit(parent, train, ds.COLD38["A16"])
    h = model.meta["signal_v5"]
    z = life_state._flight(h, train["x"])-h["mean"]
    sy = train["y"]
    centers = np.stack([np.median(z[g[sy[g] > .75*sy[g].max()]], axis=0)
                        for g in ds.sections(sy)])
    for name, amplitudes in (("replay4", (0,)), ("replay4weak", (-1, 1)), ("replay4strong", (-2, 2))):
        directions = [np.zeros(12)] if name == "replay4" else centers-centers.mean(0)
        for direction in directions:
            for a in amplitudes:
                moved = full["x"].copy()
                for offset in (73, 140, 207):
                    moved[:, offset:offset+12] += a*direction
                err = metric(h, ds.project(model, moved), full["y"])
                for d, ids in enumerate(ds.sections(full["y"])):
                    w = np.asarray(windows(len(ids))["S1"], dtype=float)
                    results[name].append((d, (err[:, ids]**2)@w))
    output = dict(columns=["consensus_v41", "transient_v43", "reserve_v44"])
    for name, rows in results.items():
        d = np.asarray([r[0] for r in rows])
        e = np.asarray([r[1] for r in rows])
        diff = np.sqrt(e[:, 2])-np.sqrt(e[:, 0])
        output[name] = dict(n=len(e), rmse=np.sqrt(e[:, :3].mean(0)).tolist(),
                            over_rmse=np.sqrt(e[:, 3:].mean(0)).tolist(),
                            worst=np.sqrt(e[:, :3].max(0)).tolist(),
                            wins=int((diff < -1.e-7).sum()), losses=int((diff > 1.e-7).sum()),
                            devices=[np.sqrt(e[d == i, :3].mean(0)).tolist() for i in np.unique(d)])
    return output


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    with TemporaryDirectory() as folder:
        print(json.dumps(evaluate(cli.parse_args().data, Path(folder)), indent=2, allow_nan=False))
