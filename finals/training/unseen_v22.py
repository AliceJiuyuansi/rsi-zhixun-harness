"""Frozen C predictor on all flights of one or two held training devices.

Run once per version and action, each in a fresh Python process. Example:
  python training/unseen_v22.py DATA lora_ver21 --action A5 > old.jsonl
  python training/unseen_v22.py DATA lora_ver22 --action A5 > new.jsonl
  python training/unseen_v22.py --compare old.jsonl new.jsonl > comparison.json

The intervals are fractions of a device's observed life, not contest stages.
Bias is prediction minus target. Each device has equal weight after averaging
over its partners. Omission excludes every outer test fold containing the
omitted device. It does not remove that device from other folds' fit sets.
"""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from robust_v21 import FOLDS, ROOT, inner_split, pair_key, pair_metadata

KEYS = ("version", "sha256", "action", "seed", "sigma")
BANDS = ("0-20", "20-40", "40-60", "60-100", "all")
SIGMA = 1.e-4  # Relative sensor perturbation for sensitivity analysis only.
VERSIONS = ("lora_ver19", "lora_ver20", "lora_ver21", "lora_ver22", "lora_ver23", "lora_ver24", "lora_ver25", "lora_ver26", "lora_ver27", "lora_ver28", "lora_ver29", "lora_ver30")


def perturb(inputs, rng):
    """Independent per-bin noise on 14 sensors. Keep all conditions intact."""
    from baselines.data import decode_signal
    signal = decode_signal(inputs).copy()
    signal[:, 4:] *= rng.normal(1., SIGMA, signal[:, 4:].shape)
    encoded = base64.b64encode(signal.astype("<f8", copy=False).tobytes())
    return dict(inputs, flight_f64le=encoded.decode("ascii"))


def freeze(folder, cfg, training, audit, action):
    """Use the same internal fit/audit split and first-fit gate as robust_v21."""
    from baselines.data import read_dataset
    from baselines.model import Model
    import drift
    import signals

    files = SimpleNamespace(train_path=folder/"fit.jsonl", validation_path=folder/"audit.jsonl")
    files.train_path.write_bytes(training)
    files.validation_path.write_bytes(audit)
    data = read_dataset(files.train_path, "regression", [])
    settings = {k: cfg[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}
    base = Model("regression", data["paths"], [], data["x"], data["y"], **settings)
    base.meta["profile"] = "C"
    base.fit(data["x"], data["y"], cfg["epochs"])
    train, val = drift.splits(base, files, folder)
    trial = signals.fit(base, train, signals.PLANS["C"][action])
    before, after = (signals.measure(m, val) for m in (base, trial))
    accepted = bool(after["rmse"] < before["rmse"] and signals.guard(before, after))
    (trial if accepted else base).save(folder/"checkpoint.npz")
    return dict(accepted=accepted, validation_rmse=[before["rmse"], after["rmse"]])


def evaluate(folder, inputs, seed):
    """Reload once, then invoke the release's one-flight entry in shuffled order."""
    from contest_submission import predict

    def query(features):
        sample = SimpleNamespace(task="regression", inputs=features,
                                 context={"artifact": {"checkpoint_paths": ["checkpoint.npz"]}})
        value = predict(sample, folder)["value"]
        if not np.isfinite(value) or value < 0:
            raise ValueError("invalid cold prediction")
        return value

    rng = np.random.default_rng(seed)
    predictions = np.empty((len(inputs), 2))
    order = rng.permutation(len(inputs))
    for i in order:
        predictions[i, 0] = query(inputs[i])
        predictions[i, 1] = query(perturb(inputs[i], rng))
    # Catch accidental dependence on earlier requests or mutable lookup state.
    for i in order[:5]:
        np.testing.assert_allclose(query(inputs[i]), predictions[i, 0], rtol=0., atol=1.e-8)
    return predictions


def by_age(pred, y):
    error = pred-y[:, None]
    shift = pred[:, 1]-pred[:, 0]
    bin_id = np.minimum(3, 5*np.arange(len(y))//len(y))
    out = {}
    for i, band in enumerate(BANDS):
        mask = bin_id == i if band != "all" else np.ones(len(y), bool)
        out[band] = dict(n=int(mask.sum()), bias=error[mask].mean(0).tolist(),
                         mse=np.square(error[mask]).mean(0).tolist(),
                         movement_mse=float(np.square(shift[mask]).mean()))
    return out


def run(data, tmp, action, seed, version=None):
    raw = (data/"C/public/train.jsonl").read_bytes()
    rows = raw.splitlines(keepends=True)
    # Use targets only to delimit complete units and score held predictions.
    metadata = [(r["id"], r["answer"]) for r in map(json.loads, rows)]
    if len({k for k, _ in metadata}) != len(rows):
        raise ValueError("duplicate public training sample ID")
    y = np.asarray([v for _, v in metadata], dtype=float)
    units = np.split(np.arange(len(y)), np.flatnonzero(np.diff(y) > 0)+1)
    if len(units) != 4 or min(map(len, units)) < 50 or not np.isfinite(y).all():
        raise ValueError("expected four complete public training devices")
    cfg = json.loads((data/"C/baselines/configs/C.json").read_bytes())
    for held in FOLDS:
        fit, audit = inner_split(units, held, seed)
        test = np.concatenate([units[i] for i in held])
        if sorted(fit+audit+test.tolist()) != list(range(len(rows))):
            raise ValueError("overlapping or incomplete fold")
        training = b"".join(rows[i] for i in fit)
        validation = b"".join(rows[i] for i in audit)
        folder = tmp/("-".join(map(str, held)))
        folder.mkdir()
        receipt = freeze(folder, cfg, training, validation, action)
        # The predictor gets only the v4 inputs for one flight at a time.
        pred = evaluate(folder, [json.loads(rows[i])["inputs"] for i in test], [seed, 22, *held])
        parts = np.split(pred, np.cumsum([len(units[i]) for i in held])[:-1])
        devices = {str(i): by_age(p, y[units[i]]) for i, p in zip(held, parts, strict=True)}
        draw = [sha256(raw).hexdigest(), sha256(training).hexdigest(), sha256(validation).hexdigest(),
                cfg, held, seed]
        pairing = pair_metadata(draw, action, [SIGMA, BANDS], version)
        yield dict(held=held, seed=seed, action=action, sigma=SIGMA, **pairing,
                   **receipt, devices=devices)


def summarize(rows, band, column):
    def device(i, omit=None):
        cells = [r["devices"][str(i)][band] for r in rows if i in r["held"] and omit not in r["held"]]
        return np.mean([[v["mse"][column], v["bias"][column], v["movement_mse"]] for v in cells], 0)
    mse, bias, movement = np.array([device(i) for i in range(4)]).T
    omit = [np.sqrt(np.mean([device(i, k)[0] for i in range(4) if i != k])) for k in range(4)]
    return dict(rmse=float(np.sqrt(mse.mean())), bias=float(bias.mean()),
                worst_rmse=float(np.sqrt(mse.max())), worst_device=int(mse.argmax()),
                device_rmse=np.sqrt(mse).tolist(), device_bias=bias.tolist(),
                omit_rmse=omit, movement_rms=float(np.sqrt(movement.mean())))


def verify(root, version, digest):
    if version not in VERSIONS or f"{digest}  {version}.zip" not in (root/"SHA256SUMS").read_text().splitlines():
        raise ValueError("unrecognized version or archive digest")


def compare(root, paths):
    results, pairs = [], None
    for path in paths:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if [tuple(r["held"]) for r in rows] != FOLDS:
            raise ValueError("incomplete or reordered fold set")
        identity = tuple(rows[0][k] for k in KEYS)
        version, digest, action, seed, sigma = identity
        verify(root, version, digest)
        for r in rows:
            if tuple(r[k] for k in KEYS) != identity:
                raise ValueError("mixed experiment metadata")
        if pairs is None:
            reference = action
        signatures = [pair_key(r, reference) for r in rows]
        if pairs is not None and pairs != signatures:
            raise ValueError("unpaired data, actions or seeds")
        pairs = signatures
        result = dict(version=version, sha256=digest, action=action, seed=seed, sigma=sigma)
        for k, name in enumerate(("single", "double"), 1):
            block = [r for r in rows if len(r["held"]) == k]
            group = dict(rejected=[r["held"] for r in block if not r["accepted"]])
            for j, condition in enumerate(("clean", "noise")):
                group[condition] = {band: summarize(block, band, j) for band in BANDS}
            result[name] = group
        results.append(result)
    print(json.dumps(results, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?")
    parser.add_argument("version", choices=VERSIONS, nargs="?")
    parser.add_argument("--action", choices=("A5", "A7", "A3", "A4", "A6"), default="A5")
    parser.add_argument("--seed", type=int, default=271822)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--compare", type=Path, nargs=2, metavar=("OLD", "NEW"))
    args = parser.parse_args()
    if args.compare:
        return compare(args.root, args.compare)
    if not args.data or not args.version:
        parser.error("provide data and one version, or --compare OLD NEW")
    if args.action == "A6" and args.version != "lora_ver30":
        raise ValueError("dynamic requires v30")
    if args.action in ("A3", "A4") and args.version not in ("lora_ver29", "lora_ver30"):
        parser.error("pulse and range require lora_ver29 or newer")
    path = args.root/"dist"/(args.version+".zip")
    digest = sha256(path.read_bytes()).hexdigest()
    verify(args.root, args.version, digest)
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        with ZipFile(path) as z:
            z.extractall(folder)
        sys.path.insert(0, str(folder/"src"))
        for row in run(args.data, folder, args.action, args.seed, args.version):
            print(json.dumps(dict(row, version=args.version, sha256=digest), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
