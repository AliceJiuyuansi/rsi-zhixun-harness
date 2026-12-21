"""Evaluate baseline shifts, using only the four public training engines.

Perturb decoded log gas responses, retaining flight dynamics and labels.
This isolates a sensor baseline error. It does not simulate real new engines.
The first three readouts share the same frozen wear projection. A13
uses the flight head from ver37 on the same fit and perturbations.
"""
import argparse
from hashlib import sha256
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

legacy_worker = __name__ == "__main__" and "--flight37" in sys.argv
if legacy_worker:
    archive = Path(__file__).resolve().parents[1]/"dist/lora_ver37.zip"
    digest = sha256(archive.read_bytes()).hexdigest()
    assert f"{digest}  {archive.name}" in (archive.parent.parent/"SHA256SUMS").read_text().splitlines()
    sys.path.insert(0, str(archive/"src"))
    import device_state, cold_v36, decision
    assert decision.VERSION == "lora_ver37"
    assert all(str(archive) in mod.__file__ for mod in (device_state, cold_v36, decision))

from bench_response_v38 import device_state as ds, read_dataset, windows
from bench_cold_v36 import fit_start
import censor_v39
import life_state
import response_v38

if legacy_worker:
    sys.path.insert(0, str(archive/"src"))
    assert ds is device_state


def check(data, folder, flight37=False):
    if not flight37:
        legacy = json.loads(subprocess.check_output(
            [sys.executable, "-B", __file__, data, "--flight37"]))
    cfg = json.loads((data/"C/baselines/configs/C.json").read_bytes())
    source = data/"C/public/train.jsonl"
    raw = source.read_bytes().splitlines(keepends=True)
    full = read_dataset(source, "regression", [], extend=True)
    scenarios = []
    for engine, held in enumerate(ds.sections(full["y"])):
        parent, train = fit_start(folder, raw, np.setdiff1d(np.arange(len(raw)), held), cfg)
        model = ds.fit(parent, train, ds.COLD36["A13"] if flight37 else ds.COLD38["A16"])
        h = model.meta["signal_v5"]
        z = life_state._flight(h, train["x"])-h["mean"]
        y = train["y"]
        centers = np.stack([np.median(z[g[y[g] > .75*y[g].max()]], axis=0)
                            for g in ds.sections(y)])
        w = np.asarray(windows(len(held))["S1"], dtype=float)
        shifts = [(None, 0, np.zeros(12))]
        for i, delta in enumerate(centers-centers.mean(0)):
            shifts.extend((i, sign, sign*delta) for sign in (-2, -1, 1, 2))
        for source_id, multiplier, shift in shifts:
            x = full["x"][held].copy()
            for offset in (73, 140, 207):
                x[:, offset:offset+12] += shift
            # Exact teacher projection, apart from the controlled perturbation.
            p = ds.project(model, x)
            key = (engine, source_id, multiplier)
            if flight37:
                scenarios.append([key, shift.tolist(), ds.predict(h, p).tolist()])
                continue
            ref_key, old_shift, reference = legacy[len(scenarios)]
            np.testing.assert_allclose(shift, old_shift, atol=1.e-12, rtol=0.)
            assert tuple(ref_key) == key
            base = ds.predict({k:v for k,v in h.items() if k != "response38"}, p[:, :19])
            old = response_v38.cold(h, p, base)
            new = censor_v39.cold(h, p, base)
            errors = np.column_stack((base, old, new, reference))-full["y"][held, None]
            scenarios.append(dict(engine=engine, source=source_id, multiplier=multiplier,
                                  rmse=np.sqrt(w@(errors**2)).tolist(), bias=(w@errors).tolist()))
    if flight37:
        return scenarios
    out = dict(columns=["scale", "clock38", "clock39", "flight37"], scenarios=scenarios)
    for stress, label in ((False, "regular"), (True, "stress")):
        values = [r for r in scenarios if bool(r["multiplier"]) == stress]
        a = np.array([r["rmse"] for r in values])
        out[label] = dict(n=len(values), rmse=np.sqrt((a*a).mean(0)).tolist(),
                          worst=a.max(0).tolist(), better=int((a[:, 2] < a[:, 1]-1.e-7).sum()),
                          worse=int((a[:, 2] > a[:, 1]+1.e-7).sum()),
                          better_vs_flight=int((a[:, 2] < a[:, 3]-1.e-7).sum()),
                          worse_vs_flight=int((a[:, 2] > a[:, 3]+1.e-7).sum()))
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("--flight37", action="store_true", help=argparse.SUPPRESS)
    args = cli.parse_args()
    with TemporaryDirectory() as tmp:
        print(json.dumps(check(args.data, Path(tmp), args.flight37), allow_nan=False, indent=2))
