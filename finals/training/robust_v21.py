"""Prequential C stress tests with device-balanced reporting, using train.jsonl only.

Run each pinned release in a fresh process. The six schedules on each outer
fold are repeated measures, not additional engines. In the mixed group each
engine appears with all three partners. Report the two groups separately.
"""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CASES = ("early", "late", "early_gaps", "middle_gaps", "late_gaps", "stagger")
FOLDS = [ids for size in (1, 2) for ids in combinations(range(4), size)]


def plan(units, held, case, seed):
    """Choose ordered subtraces by position only. No model sees the positions."""
    index = CASES.index(case)
    rng = np.random.default_rng([seed, index, *held])
    order = held if index % 2 == 0 else held[::-1]
    source = np.resize(order, 25)
    rows = np.empty(25, dtype=int)
    for pos, i in enumerate(order):
        unit = units[i]
        n = int((source == i).sum())
        if case.startswith("block_"):
            # New random lengths and origins per device, no endpoint anchor.
            width = rng.integers(n, len(unit)+1)
            start = rng.integers(len(unit)-width+1)
            block = np.sort(rng.choice(unit[start:start+width], size=n, replace=False))
        elif case == "early":
            block = unit[:n]
        elif case == "late":
            block = unit[-n:]
        else:
            width = len(unit)//2
            begin = {"early_gaps": 0, "middle_gaps": (len(unit)-width)//2,
                     "late_gaps": len(unit)-width, "stagger": pos*(len(unit)-width)}[case]
            # In mixed stagger, one unit starts early and its partner late.
            # The single-device control has unequal gaps across the whole life.
            window = unit if case == "stagger" and len(held) == 1 else unit[begin:begin+width]
            block = np.sort(rng.choice(window, size=n, replace=False))
        rows[source == i] = block
    if len(np.unique(rows)) != len(rows):
        raise ValueError("duplicate observation within schedule")
    # Vary which of the five already scored rows enters validation.
    offsets = rng.permutation(5)[:4]
    return rows, source, offsets


def inner_split(units, held, seed):
    """Hold out one row per five within each source device before any fitting."""
    fit, audit = [], []
    for i, unit in enumerate(units):
        if i in held:
            continue
        rng = np.random.default_rng([seed, 100, i])
        chosen = np.array([rng.choice(g) for g in np.array_split(unit, len(unit)//5)])
        fit.extend(np.setdiff1d(unit, chosen))
        audit.extend(chosen)
    if (len(set(fit + audit)) != len(fit + audit)
            or set(fit + audit).intersection(np.concatenate([units[i] for i in held]))):
        raise ValueError("outer fold contamination")
    return fit, audit


def pair_metadata(draw, action, tail, version):
    # Historic digests included the cold action. Reproduce them exactly for
    # the same draw to support pairing against cached A5 and A7 baselines.
    def key(label):
        return sha256(json.dumps([*draw, label, *tail], sort_keys=True).encode()).hexdigest()
    result = {"pair": key(action)}
    if version in ("lora_ver29", "lora_ver30"):
        result["pair_as"] = {a: key(a) for a in ("A5", "A7", "A3", "A4", "A6")}
    return result


def replay(data, folder, action, seed, version=None):
    import drift
    import signals
    from baselines.data import read_dataset
    from baselines.model import Model
    from evidence import TrainingSplit

    path = data/"C/public/train.jsonl"
    raw = path.read_bytes().splitlines(keepends=True)
    # The full file is decoded row by row without collecting fit statistics.
    # Use labels here only to find the outer trajectory boundaries.
    original = read_dataset(path, "regression", [], extend=True)
    x, y = original["x"], original["y"]
    units = np.split(np.arange(len(y)), np.flatnonzero(np.diff(y) > 0)+1)
    if len(units) != 4 or min(map(len, units)) < 50 or len(raw) != len(y):
        raise ValueError("expected four v4 training trajectories")
    cfg = json.loads((data/"C/baselines/configs/C.json").read_bytes())
    settings = {k: cfg[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}
    width = len(original["paths"])
    files = SimpleNamespace(train_path=folder/"fit.jsonl", validation_path=folder/"audit.jsonl")

    for held in FOLDS:
        fit, audit = inner_split(units, held, seed)
        fit_bytes = b"".join(raw[i] for i in fit)
        files.train_path.write_bytes(fit_bytes)
        files.validation_path.write_bytes(b"".join(raw[i] for i in audit))
        base = Model("regression", original["paths"], [], x[fit, :width], y[fit], **settings)
        base.meta["profile"] = "C"
        base.fit(x[fit, :width], y[fit], cfg["epochs"])
        # Recompute the condition normal equations from fit rows alone.
        train, val = drift.splits(base, files, folder)
        first = signals.fit(base, train, signals.PLANS["C"][action])
        parent, trial = (signals.measure(m, val) for m in (base, first))
        accepted = bool(trial["rmse"] < parent["rmse"] and signals.guard(parent, trial))
        if accepted:
            initial_x = drift.project(first, train["x"])
            initial_v = drift.project(first, val["x"])
        initial_hash = sha256(fit_bytes)
        for case in CASES:
            rows, source, offsets = plan(units, held, case, seed)
            draw = [original["sha256"], train["sha256"], val["sha256"], cfg,
                    held, case, seed, rows.tolist(), offsets.tolist()]
            metadata = pair_metadata(draw, action, ["A7"], version)
            active = first if accepted else base
            # A rejected cold fit retains the starting MLP for all five stages.
            # Do not force an update on a model without a projection anchor.
            if accepted:
                tx, ty, vx, vy = initial_x, train["y"], initial_v, val["y"]
            consumed = len(train["y"])
            digest = initial_hash.copy()
            errors, adopted, reasons, scales = [], [], [], []
            for stage, block in enumerate(rows.reshape(5, 5)):
                prediction = active.predict(x[block] if accepted else x[block, :width])
                errors.append(prediction - y[block])
                if stage == 4:
                    break
                if not accepted:
                    reasons.append("initial_rejected")
                    continue
                # Only now release this block, four fit rows and one audit row.
                mask = np.arange(5) == offsets[stage]
                added, fresh = block[~mask], block[mask]
                projected = drift.project(active, x[block])
                tx, ty = np.vstack((tx, projected[~mask])), np.r_[ty, y[added]]
                vx, vy = np.vstack((vx, projected[mask])), np.r_[vy, y[fresh]]
                digest.update(b"".join(raw[i] for i in added))
                backlog = active.meta["signal_v5"].get("transfer") in (25, 26, 27, 28, 29, 30)
                start = consumed if backlog else len(ty)-len(added)
                update = TrainingSplit(x=tx, y=ty, projected=True, sha256=digest.hexdigest(),
                                       new=np.arange(len(ty)) >= start)
                check = dict(x=vx, y=vy, projected=True, new=np.arange(len(vy)) >= len(vy)-len(fresh))
                spec = drift.updates("C", active.meta["signal_v5"], len(added))["A7"]
                child = signals.fit(active, update, spec)
                before = signals.measure(active, check)
                _, verdict = drift.select_update("C", active, child, update, before, check)
                if verdict["passed"] and verdict.get("validation", True):
                    if "scale_readout" in child.meta["signal_v5"]:
                        scales.append(dict(after=stage+1, kept=verdict.get("retained_core", False),
                                           **child.meta["signal_v5"]["scale_readout"]))
                    active = child
                    consumed = len(ty)
                    adopted.append(stage+1)
                    reasons.append("pass")
                else:
                    reasons.append(verdict.get("risk") or verdict.get("reason", "rejected"))
            err = np.asarray(errors)
            stage_units = source.reshape(5, 5)
            device_mse = {str(i): [float(np.mean(e[ids == i]**2))
                                   for e, ids in zip(err, stage_units)] for i in held}
            yield dict(**metadata, group="single" if len(held) == 1 else "mixed",
                       held=held, fold="+".join(map(str, held)), schedule=case, seed=seed,
                       action=action, update="A7", count=len(rows), init_accepted=accepted,
                       initial_rmse=[parent["rmse"], trial["rmse"]], device_mse=device_mse,
                       rmse=np.sqrt(np.mean(err**2, axis=1)).tolist(), bias=err.mean(1).tolist(),
                       adopted_after=adopted, reason=reasons, scales=scales)


def summarize(rows):
    """Average stages within devices before aggregating across four devices."""
    def per_engine(omit=None):
        # Remove the entire mixed trace when the omitted engine was a partner.
        return np.array([np.mean([r["device_mse"][str(i)] for r in rows
                                  if i in r["held"] and omit not in r["held"]], axis=0)
                         for i in range(4) if i != omit])
    means = per_engine()
    return dict(schedules=len(rows), rejected_folds=sorted({r["fold"] for r in rows if not r["init_accepted"]}),
                per_device=np.sqrt(means.mean(1)).tolist(), stages=np.sqrt(means.mean(0)).tolist(),
                pooled=float(np.sqrt(means.mean())), worst=float(max(max(r["rmse"]) for r in rows)),
                omit_device=[float(np.sqrt(per_engine(i).mean())) for i in range(4)])


def pair_key(row, reference):
    if row["action"] == reference:
        return row["pair"]
    alternatives = row.get("pair_as", {})
    if alternatives.get(row["action"]) != row["pair"] or reference not in alternatives:
        raise ValueError("missing cross-action draw digest")
    return alternatives[reference]


def compare(paths):
    output = []
    expected = {(held, case) for held in FOLDS for case in CASES}
    pairs = None
    for path in paths:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if not rows:
            raise ValueError("empty schedule file")
        if pairs is None:
            reference = rows[0]["action"]
        identities = {(tuple(r["held"]), r["schedule"]): pair_key(r, reference) for r in rows}
        if (len(rows) != len(expected) or identities.keys() != expected
                or pairs is not None and pairs != identities
                or len({(r["version"], r["sha256"], r["action"]) for r in rows}) != 1):
            raise ValueError("incomplete, duplicate or unpaired schedules")
        pairs = identities
        result = {k: rows[0][k] for k in ("version", "sha256", "action")}
        if rows[0].get("without_scale"):
            result["without_scale"] = True
        for group in ("single", "mixed"):
            result[group] = summarize([r for r in rows if r["group"] == group])
        output.append(result)
    print(json.dumps(output, allow_nan=False, indent=2))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path, nargs="?")
    cli.add_argument("version", choices=["lora_ver20", "lora_ver21", "lora_ver22", "lora_ver23", "lora_ver24", "lora_ver25", "lora_ver26", "lora_ver27", "lora_ver28", "lora_ver29", "lora_ver30"], nargs="?")
    cli.add_argument("--root", type=Path, default=ROOT, help="finals directory containing SHA256SUMS and dist/")
    cli.add_argument("--action", choices=["A7", "A5", "A3", "A4", "A6"], default="A7")
    cli.add_argument("--blocks", action="store_true", help="12 random contiguous support intervals per fold")
    cli.add_argument("--without-scale", action="store_true",
                     help="offline ver23 ablation only, bypass the temporary readout")
    cli.add_argument("--seed", type=int, default=102721)
    cli.add_argument("--compare", type=Path, nargs=2, metavar=("OLD", "NEW"))
    args = cli.parse_args()
    if args.blocks:
        global CASES
        CASES = tuple(f"block_{i}" for i in range(12))
    if args.compare:
        return compare(args.compare)
    if not args.data or not args.version:
        cli.error("provide data and version or --compare OLD NEW")
    if args.action == "A6" and args.version != "lora_ver30":
        raise ValueError("dynamic requires v30")
    if args.action in ("A3", "A4") and args.version not in ("lora_ver29", "lora_ver30"):
        cli.error("pulse and range require lora_ver29 or newer")
    archive = args.root/"dist"/(args.version+".zip")
    digest = sha256(archive.read_bytes()).hexdigest()
    if f"{digest}  {archive.name}" not in (args.root/"SHA256SUMS").read_text().splitlines():
        raise ValueError("release hash mismatch")
    with TemporaryDirectory() as tmp:
        with ZipFile(archive) as z:
            z.extractall(tmp)
        sys.path.insert(0, str(Path(tmp)/"src"))
        if args.without_scale:
            if args.version != "lora_ver23":
                cli.error("only ver23 has the optional scale")
            import cohort
            cohort.fit_scale = lambda *args: None
        for result in replay(args.data, Path(tmp), args.action, args.seed, args.version):
            result["without_scale"] = args.without_scale
            print(json.dumps(dict(result, version=args.version, sha256=digest), allow_nan=False))


if __name__ == "__main__":
    main()
