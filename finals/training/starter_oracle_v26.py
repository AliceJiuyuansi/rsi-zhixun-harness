"""Frozen C starter and cold experts on held training devices, with no releases.

S2 measures a frozen forecast, not a second-stage update. Each schedule uses
the same devices and may share flights with another schedule. The switch and
convex oracles use the held answer only for reporting and are not deployable.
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

from oracle_v25 import ROOT, digest, schedules

VERSIONS = ("lora_ver25", "lora_ver26")
ACTIONS = ("A7", "A5")


def selected_actions(version, requested):
    if version == "lora_ver29" and "A6" in requested:
        return ("A4", "A3")
    return tuple(requested) if version in ("lora_ver29", "lora_ver30") else ACTIONS


def parse_actions(cli):
    cli.add_argument("--actions", choices=(*ACTIONS, "A3", "A4", "A6"), nargs=2, default=ACTIONS,
                     help="Two distinct v29 choices paired with A7 then A5 from earlier versions.")
    args = cli.parse_args()
    if len(set(args.actions)) != 2:
        cli.error("select two distinct actions")
    if not args.worker and tuple(args.actions) != ACTIONS and not {"lora_ver29", "lora_ver30"}.intersection(args.versions):
        cli.error("custom actions require lora_ver29 or newer")
    return args


def worker(data, version, tmp, requested=ACTIONS):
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
    folds, errors, ablations = [], {}, {}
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
        checkpoint = tmp/f"starter-{i}.npz"
        base.save(checkpoint)
        parent = digest(checkpoint.read_bytes())
        pred = {"starter": base.predict(x[unit, :18])}
        experiments = {}
        for action in selected_actions(version, requested):
            model = state.fit(base, train, state.INITIAL[action])
            p = state.project(model, x[unit])
            pred[action] = state.predict(model.meta["signal_v5"], p)
            np.testing.assert_allclose(pred[action], model.predict(x[unit]), atol=1.e-7)
            np.testing.assert_allclose(p[:, 5], pred["starter"], atol=1.e-7)
            if version == "lora_ver26":
                import starter_guard
                h = model.meta["signal_v5"]
                source = state.core.project(model, x[unit])
                z = state.core._flight(h, x[unit])-h["mean"]
                typed, nov, vote = state.device_prior.predict(
                    h, source[:, 1], z @ h["auxiliary"], source[:, 0], source[:, 4])
                # Set the reference equal to the MLP output, then
                # neutralize the absolute warning by eliminating the gap.
                def cold_only(ref, point):
                    copy = source.copy()
                    copy[:, 5] = point
                    return starter_guard.cold(dict(h, healthy_mlp=ref), copy, nov, vote,
                                              p[:, 7], typed.copy())
                raw_only = cold_only(source[:, 5], source[:, 5])
                neither = cold_only(h["max_rul"], h["max_rul"])
                experiments[action] = np.stack([neither, raw_only, pred[action]])
            check = tmp/f"starter-{i}-{action}.npz"
            base.save(check)
            if digest(check.read_bytes()) != parent:
                raise ValueError("cold expert changed the starting model")
        scored = {}
        for mode, ids in schedules(np.arange(len(unit))):
            scored[mode] = digest(b"".join(raw[j] for j in unit[ids[:10]]))
            residuals = np.stack([p[ids[:10]]-y[unit[ids[:10]]] for p in pred.values()])
            errors.setdefault(mode, []).append(residuals.reshape(3, 2, 5).tolist())
            for action, values in experiments.items():
                diff = values[:, ids[:5]]-y[unit[ids[:5]]]
                ablations.setdefault(mode, {}).setdefault(action, []).append(diff.tolist())
        folds.append(dict(device=i, train=train["sha256"], parent=parent, scored=scored))
    pair = dict(data=original["sha256"], config=digest(config), seed=cfg["seed"], folds=folds)
    return dict(archive=checksum, pair=pair, errors=errors, ablations=ablations)


def metrics(e):
    rmse = np.sqrt((e**2).mean(axis=1))
    return dict(rmse=float(np.sqrt((e**2).mean())), bias=float(e.mean()),
                per_device=rmse.tolist(), worst=float(rmse.max()))


def compare(starter, cold):
    # Oracle convex interpolation is the distance from zero to the segment
    # spanned by the two signed errors. Opposite signs permit zero error.
    wins = np.abs(starter) < np.abs(cold)
    opposite = starter*cold < 0.
    switch = np.where(wins, starter, cold)
    return dict(cold=metrics(cold), starter_25pct=metrics(.75*cold+.25*starter),
                starter_50pct=metrics(.5*(cold+starter)), oracle_switch=metrics(switch),
                oracle_convex=metrics(np.where(opposite, 0., switch)),
                starter_wins=int(wins.sum()), cold_wins=int((np.abs(starter) > np.abs(cold)).sum()),
                starter_low_cold_high=int((opposite & (starter < 0.)).sum()),
                starter_high_cold_low=int((opposite & (starter > 0.)).sum()))


def changes(starter, old, new):
    # An observed change towards the starter need not come solely from its gate.
    moved = np.abs(new-old) > 1.e-7
    towards = moved & (np.abs(new-starter) < np.abs(old-starter))
    improved = np.abs(new) < np.abs(old)
    bracket = (starter < 0.) & (old > 0.)
    return dict(changed=int(moved.sum()), towards_starter=int(towards.sum()),
                towards_helped=int((towards & improved).sum()),
                towards_hurt=int((towards & (np.abs(new) > np.abs(old))).sum()),
                towards_when_starter_low_cold_high=int((towards & bracket).sum()),
                devices_improved=int(((new**2).mean(1) < (old**2).mean(1)).sum()))


def audit(data, versions, requested=ACTIONS):
    workers = {}
    for version in versions:
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"worker.json"
            subprocess.run([sys.executable, "-B", __file__, data, "--worker", version, tmp,
                            "--actions", *requested], check=True)
            workers[version] = json.loads(path.read_text())
    ref = workers[versions[0]]
    if any(w["pair"] != ref["pair"] for w in workers.values()):
        raise ValueError("different starting checkpoints, folds or data")
    action_order = {v: selected_actions(v, requested) for v in versions}
    modes = {}
    for mode in ref["errors"]:
        modes[mode] = {}
        for k, label in enumerate(("S1", "frozen_S2")):
            rows = {v: np.asarray(w["errors"][mode])[:, :, k, :] for v, w in workers.items()}
            starter = rows[versions[0]][:, 0]
            result = dict(n=starter.size, starter=metrics(starter), three_way_switch={})
            for v, values in rows.items():
                np.testing.assert_array_equal(values[:, 0], starter)
                result[v] = {a: compare(starter, values[:, j]) for j, a in enumerate(action_order[v], 1)}
                best = np.argmin(np.abs(values), axis=1, keepdims=True)
                result["three_way_switch"][v] = metrics(np.take_along_axis(values, best, axis=1)[:, 0])
            if len(rows) == 2:
                a, b = rows.values()
                result["changes"] = {name: changes(starter, a[:, j], b[:, j])
                                     for j, name in enumerate(action_order[versions[1]], 1)}
            if k == 0 and "lora_ver26" in workers:
                result["starter_ablation"] = {}
                for action, experiments in workers["lora_ver26"]["ablations"][mode].items():
                    neither, raw, full = np.asarray(experiments).transpose(1, 0, 2)
                    result["starter_ablation"][action] = dict(
                        without_starter=metrics(neither), absolute_only=metrics(raw), full=metrics(full),
                        absolute_moves=int((np.abs(raw-neither) > 1.e-7).sum()),
                        relative_moves=int((np.abs(full-raw) > 1.e-7).sum()))
            modes[mode][label] = result
    return dict(protocol="frozen S1 and S2, no updates, errors = prediction minus answer",
                action_order=action_order, archives={v: w["archive"] for v, w in workers.items()}, **ref["pair"], modes=modes)


if __name__ == "__main__":
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("--versions", choices=(*VERSIONS, "lora_ver27", "lora_ver28", "lora_ver29", "lora_ver30"), nargs="+", default=VERSIONS)
    cli.add_argument("--worker", nargs=2, help=SUPPRESS)
    args = parse_actions(cli)
    if args.worker:
        version, folder = args.worker
        result = worker(args.data, version, Path(folder), args.actions)
        (Path(folder)/"worker.json").write_text(json.dumps(result, allow_nan=False))
    else:
        print(json.dumps(audit(args.data, args.versions, args.actions), allow_nan=False, indent=2))
