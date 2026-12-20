"""Flight-order and operating-curve controls for the C cold readout.

Run after package.py all. Use only C/public/train.jsonl. For each ablation,
replace the FIR component alone and refit all three heads, preserving the
v29 pulse calculation on the same, unperturbed raw flight and parent. The
hindsight two-expert Oracle never drives training or a submitted decision.
"""
from argparse import ArgumentParser
from itertools import combinations
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from oracle_v25 import ROOT, digest, schedules


def without_memory(design, response, count, current):
    """Same equilibrium descriptors as deployment with lagged inputs deleted."""
    n = len(response)
    widths = count//n + (np.arange(n) < count % n)
    rate = np.zeros((n, 6))
    if current:
        inputs = np.column_stack((design[:, :5], response[:, 8]))
        dt = (widths[:-1]+widths[1:])/40.
        rate[1:] = np.diff(inputs, axis=0)/dt[:, None]
    # Include the same static terms, regularization and response dimension.
    # Zero coefficients for the dropped columns are equivalent to deletion.
    dynamic = np.column_stack((rate, np.zeros_like(rate)))
    phi = np.column_stack((dynamic, design, np.abs(dynamic)))
    center = phi.mean(0)
    phi -= center
    gram, rhs = phi.T @ phi, phi.T @ response
    out = []
    for ids, ridge in ((np.arange(17), .005), (np.arange(67), .01),
                       (np.r_[0:32, 67:79], .005)):
        a = gram[np.ix_(ids, ids)]
        a.flat[::len(ids)+1] += len(phi)*ridge
        out.append(response.mean(0)-center[ids] @ np.linalg.solve(a, rhs[ids]))
    return np.concatenate(out)


def perturbation(inputs, seeds, rngs):
    from baselines.data import decode_signal
    import sysid_v30 as dyn
    s, count = decode_signal(inputs), inputs["sample_count"]
    d, r = dyn._terms(s)
    controls = {"FIR": dyn.observe(s, count, d, r),
                "static": without_memory(d, r, count, False),
                "current": without_memory(d, r, count, True)}
    # Equal bin widths, same permutations across all sensor and input columns.
    m = count % len(s)
    ids = np.arange(len(s))
    for seed, rng in zip(seeds, rngs, strict=True):
        order = np.r_[rng.permutation(ids[:m]), rng.permutation(ids[m:])]
        controls[f"shuffle_{seed}"] = dyn.observe(s[order], count, d[order], r[order])
    return controls


def reduce_groups(rows):
    result = {}
    for key in rows[0]:
        outcomes = np.array([np.mean(group[key]**2) for group in rows])
        base = np.array([np.mean(group["A3"]**2) for group in rows])
        result[key] = dict(rmse=float(np.sqrt(outcomes.mean())),
                           per_device_rmse=np.sqrt(outcomes).tolist(),
                           pooled_bias=float(np.concatenate([group[key] for group in rows]).mean()),
                           best_count=int((outcomes+1.e-7 < base).sum()),
                           worse_count=int((outcomes > base+1.e-7).sum()))
    return result


def evaluate(data, root, folder, seeds):
    archive = root/"dist/lora_ver29.zip"
    checksum = digest(archive.read_bytes())
    if f"{checksum}  {archive.name}" not in (root/"SHA256SUMS").read_text().splitlines():
        raise ValueError("missing or invalid ver29 control ZIP")
    with ZipFile(archive) as source:
        source.extractall(folder)
    sys.path[:0] = [str(folder/"src"), str(root/"src")]
    import device_state as v29
    import sysid_v30 as dyn
    from baselines.data import read_dataset
    from baselines.model import Model
    from evidence import TrainingSplit

    config = (data/"C/baselines/configs/C.json").read_bytes()
    cfg = json.loads(config)
    settings = {k: cfg[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}
    path = data/"C/public/train.jsonl"
    raw = path.read_bytes().splitlines(keepends=True)
    y = np.array([json.loads(r)["answer"] for r in raw])
    units = np.split(np.arange(len(y)), np.flatnonzero(np.diff(y) > 0)+1)
    if len(units) != 4 or min(map(len, units)) < 25:
        raise ValueError("requires four full training devices")
    rngs = [np.random.default_rng(seed) for seed in seeds]
    # All transforms above are single-flight signal encoders, with no
    # population or target statistics. Fitted heads use source rows only.
    obs = [perturbation(json.loads(line)["inputs"], seeds, rngs) for line in raw]
    controls = {key: np.stack([row[key] for row in obs]) for key in obs[0]}
    v29_inputs = read_dataset(path, "regression", [], extend=True)
    reports, folds = {}, []
    for size in (1, 2):
        windows = {}
        for hold in combinations(range(4), size):
            source_ids = np.concatenate([u for k, u in enumerate(units) if k not in hold])
            fit_file = folder/"fit.jsonl"
            fit_file.write_bytes(b"".join(raw[j] for j in source_ids))
            stats = {}
            tr = TrainingSplit(read_dataset(fit_file, "regression", [], extend=True, stats=stats),
                               condition=stats)
            np.testing.assert_array_equal(tr["y"], y[source_ids])
            groups = v29.sections(tr["y"])
            x0 = tr["x"][:, :18]
            base = Model("regression", tr["paths"], [], x0, tr["y"], **settings)
            base.meta["profile"] = "C"
            base.fit(x0, tr["y"], cfg["epochs"])
            model = v29.fit(base, tr, v29.INITIAL["A3"])
            h = model.meta["signal_v5"]
            models = {name: dyn.fit(x[source_ids], tr["y"], groups)
                      for name, x in controls.items()}
            models = json.loads(json.dumps(models, allow_nan=False))
            for i in hold:
                ids = units[i]
                p = v29.project(model, v29_inputs["x"][ids])
                prior = v29.predict(h, p)
                errors = {"A3": prior-y[ids]}
                for name, params in models.items():
                    projection = np.column_stack([p, dyn.predict(params, controls[name][ids])])
                    actual = dyn.fuse(h, projection, prior)
                    if name == "FIR":
                        np.testing.assert_allclose(
                            dyn.fuse(h, projection[:1], prior[:1]), actual[:1], atol=1.e-7, rtol=0.)
                        # If type evidence is absent, test abstaining on weak wear too.
                        errors["abstain_without_type"] = np.where(
                            np.abs(p[:, 9]) < 1.e-10, prior, actual)-y[ids]
                    errors[name] = actual-y[ids]
                errors["oracle"] = np.where(np.abs(errors["A3"]) < np.abs(errors["FIR"]),
                                             errors["A3"], errors["FIR"])
                local = np.arange(len(ids))
                spans = {"first_quarter": local[:len(local)//4], "all": local}
                for mode, index in schedules(local):
                    spans[mode+"_S1"] = index[:5]
                    spans[mode+"_frozen_S2"] = index[5:10]
                for seed in seeds:
                    first = np.random.default_rng(seed).integers(0, len(ids)-4, size=64)
                    spans[f"random_{seed}"] = (first[:, None]+np.arange(5)).ravel()
                for window, selection in spans.items():
                    windows.setdefault(window, []).append({k: v[selection] for k, v in errors.items()})
                folds.append(dict(held=hold, target=i, sha256=tr["sha256"]))
        reports[f"hold_{size}"] = {window: reduce_groups(rows) for window, rows in windows.items()}
    return dict(control=checksum, sysid=digest(Path(dyn.__file__).read_bytes()),
                train=digest(path.read_bytes()), config=digest(config), folds=folds,
                protocol="Frozen predictions. Equal RMSE weight across engine/fold combinations. "
                         "Only FIR inputs are perturbed. Oracle uses individual held truths.",
                results=reports)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--seeds", nargs="+", type=int, default=[30301, 30302, 30303])
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        result = evaluate(args.data, args.root, Path(tmp), args.seeds)
    print(json.dumps(result, indent=2, allow_nan=False))
