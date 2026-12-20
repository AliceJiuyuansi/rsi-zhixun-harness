"""Paired, frozen C cold starts on four held training engines.

Run from finals with python -B training/stress_c_v27.py DATA > stress.json
The shifts are interventions on decoded moments, not simulated raw flights.
No held labels are fitted. The overlapping slices are diagnostics only.
"""
from argparse import ArgumentParser, SUPPRESS
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from starter_oracle_v26 import ACTIONS, ROOT, digest, schedules

VERSIONS = ("lora_ver26", "lora_ver27")
AVAILABLE = (*VERSIONS, "lora_ver28")
SHIFTS = (-4, -2, -1, 0, 1, 2, 4)
EPS = 1.e-7


def version_name(value):
    return "lora_ver"+value.removeprefix("lora_ver").removeprefix("v")


def direction(h):
    """Least Euclidean change for one noise unit of wear, preserving modes and raw heat."""
    mat = np.column_stack((h["axis"], h["auxiliary"])).T
    # Remove the thermal input column entirely. The calibrated thermal
    # residual can still change as its expected value depends on wear.
    free = np.arange(12) != 4
    rows = mat[:, free]
    scale = np.linalg.norm(rows, axis=1)
    target = np.zeros(len(rows))
    target[0] = h["noise"]
    if target[0] <= 0. or not np.all(scale > 0.):
        raise ValueError("invalid training geometry")
    step = np.zeros(12)
    step[free], _, rank, _ = np.linalg.lstsq(rows/scale[:, None], target/scale, rcond=None)
    if rank != len(rows):
        raise ValueError("degenerate constraints")
    np.testing.assert_allclose(mat @ step, target, atol=1.e-10, rtol=0.)
    return step


def probe(state, model, x, starter):
    h = model.meta["signal_v5"]
    step = direction(h)
    clean = state.project(model, x)
    np.testing.assert_allclose(clean[:, 5], starter, atol=EPS, rtol=0.)
    fields = ("axis", "auxiliary", "origin", "mean", "condition", "noise", "regime_center", "regime_scale")
    geometry = digest(json.dumps([h[k] for k in fields], allow_nan=False).encode())
    identity = dict(geometry=geometry, noise=h["noise"], norm=float(np.linalg.norm(step)),
                    clean=digest(clean[:, [1, 5, 8]].tobytes()), inputs=[])
    output = []
    for k in SHIFTS:
        query = x.copy()
        query[:, 73:85] += k*step
        identity["inputs"].append(digest(query.tobytes()))
        p = state.project(model, query)
        delta = query[:, 73:85]-x[:, 73:85]
        np.testing.assert_allclose(delta @ h["auxiliary"], 0., atol=1.e-8, rtol=0.)
        np.testing.assert_array_equal(delta[:, 4], 0.)
        np.testing.assert_allclose(p[:, 1]-clean[:, 1], k*h["noise"], atol=1.e-8, rtol=0.)
        np.testing.assert_allclose(p[:, [5, 8]], clean[:, [5, 8]], atol=1.e-8, rtol=0.)
        prediction = state.predict(h, p)
        np.testing.assert_allclose(prediction, model.predict(query), atol=EPS, rtol=0.)
        output.append(prediction)
    return identity, clean[:, 8], np.stack(output)


def worker(data, version, tmp):
    archive = ROOT/"dist"/(version+".zip")
    content = archive.read_bytes()
    checksum = digest(content)
    if f"{checksum}  {archive.name}" not in (ROOT/"SHA256SUMS").read_text().splitlines():
        raise ValueError("unverified ZIP")
    with ZipFile(BytesIO(content)) as source:
        source.extractall(tmp)
    sys.path.insert(0, str(tmp/"src"))
    import decision
    import device_state as state
    from baselines.data import read_dataset
    from baselines.model import Model
    from evidence import TrainingSplit

    if decision.VERSION != version:
        raise ValueError("wrong policy in archive")
    path = data/"C/public/train.jsonl"
    raw = path.read_bytes().splitlines(keepends=True)
    original = read_dataset(path, "regression", [], extend=True)
    x, y = original["x"], original["y"]
    units = np.split(np.arange(len(y)), np.flatnonzero(np.diff(y) > 0)+1)
    if len(units) != 4 or min(map(len, units)) < 25 or len(raw) != len(y):
        raise ValueError("expected four complete v4 C training devices")
    config = (data/"C/baselines/configs/C.json").read_bytes()
    cfg = json.loads(config)
    settings = {k: cfg[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}
    folds, errors = [], {a: {} for a in ACTIONS}
    for i, unit in enumerate(units):
        fit = tmp/"fit.jsonl"
        fit.write_bytes(b"".join(raw[j] for k, g in enumerate(units) if k != i for j in g))
        stats = {}
        train = TrainingSplit(read_dataset(fit, "regression", [], extend=True, stats=stats),
                              condition=stats)
        base_x = train["x"][:, :18]
        base = Model("regression", train["paths"], [], base_x, train["y"], **settings)
        base.meta["profile"] = "C"
        base.fit(base_x, train["y"], cfg["epochs"])
        checkpoint = tmp/f"parent-{i}.npz"
        base.save(checkpoint)
        parent = digest(checkpoint.read_bytes())
        starter = base.predict(x[unit, :18])
        idx = np.arange(len(unit))
        groups = {mode: ids[:5] for mode, ids in schedules(idx)}
        groups["quarter"] = idx[4*idx < len(unit)]
        paired = {}
        for action in ACTIONS:
            model = state.fit(base, train, state.INITIAL[action])
            info, novelty, prediction = probe(state, model, x[unit], starter)
            groups["quarter_novel"] = idx[(4*idx < len(unit)) & (novelty > 0.)]
            info["rows"] = {name: digest(ids.tobytes()) for name, ids in groups.items()}
            paired[action] = info
            for name, ids in groups.items():
                residual = prediction[:, ids]-y[unit[ids]]
                errors[action].setdefault(name, []).append(residual.tolist())
            checked = tmp/f"parent-{i}-{action}.npz"
            base.save(checked)
            if digest(checked.read_bytes()) != parent:
                raise ValueError("cold expert changed the starting model")
        folds.append(dict(device=i, train=train["sha256"], parent=parent,
                          held=digest(unit.tobytes()), probes=paired))
    pair = dict(data=original["sha256"], config=digest(config), seed=cfg["seed"], folds=folds)
    return dict(version=version, archive=checksum, pair=pair, errors=errors)


def stats(errors, index):
    # Axes are version, shift and held row. All fractions use all rows.
    e = errors[:, index]
    if not e.shape[1]:
        return dict(n=0)
    rmse = np.sqrt(np.mean(e**2, axis=1))
    changed = np.abs(e[1]-e[0]) > EPS
    movement = e-errors[:, SHIFTS.index(0)]
    return dict(n=e.shape[1], rmse=rmse.tolist(), bias=e.mean(1).tolist(),
                rmse_delta=float(rmse[1]-rmse[0]),
                rmse_relative=float(rmse[1]/rmse[0]-1.) if rmse[0] else None,
                changed_fraction=float(changed.mean()),
                improved_fraction=float((np.abs(e[1])+EPS < np.abs(e[0])).mean()),
                worsened_fraction=float((np.abs(e[0])+EPS < np.abs(e[1])).mean()),
                shift_rms=np.sqrt(np.mean(movement**2, axis=1)).tolist())


def compare(data, versions):
    workers = []
    for version in versions:
        raw = subprocess.check_output([sys.executable, "-B", __file__, data, "--worker", version])
        result = json.loads(raw)
        if result["version"] != version:
            raise ValueError("worker identity mismatch")
        workers.append(result)
    a, b = workers
    if a["pair"] != b["pair"]:
        raise ValueError("unpaired checkpoints, data, schedules, geometry or interventions")
    if versions[0] == versions[1] and a != b:
        raise ValueError("self-check failed")
    actions = {name: {} for name in ACTIONS}
    for action in ACTIONS:
        for name, left in a["errors"][action].items():
            folds = [np.stack(pair) for pair in zip(left, b["errors"][action][name], strict=True)]
            pooled = np.concatenate(folds, axis=2)
            actions[action][name] = {
                str(k): dict(pooled=stats(pooled, j), per_device=[stats(fold, j) for fold in folds])
                for j, k in enumerate(SHIFTS)}
    return dict(versions=versions, archives=[w["archive"] for w in workers], pair=a["pair"],
                protocol="Frozen S1, 5 rows per schedule. Quarter uses index/length < 0.25. "
                         "Novelty > 0 on original inputs. Shift = k times training noise. "
                         "Arrays follow versions, bias = prediction - truth. Pooled by row. "
                         "Change compares versions, shift_rms compares to the same version at k=0.",
                tolerance=EPS, actions=actions)


if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
                      BASELINE_CPU_THREADS="1")
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("--versions", choices=AVAILABLE, type=version_name, nargs=2, default=VERSIONS)
    cli.add_argument("--worker", choices=AVAILABLE, help=SUPPRESS)
    args = cli.parse_args()
    if args.worker:
        with TemporaryDirectory() as tmp:
            report = worker(args.data, args.worker, Path(tmp))
    else:
        report = compare(args.data, args.versions)
    print(json.dumps(report, allow_nan=False))
