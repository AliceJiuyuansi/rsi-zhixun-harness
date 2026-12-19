"""Paired engine holdouts. Only train on the other units and released training rows."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def replay(root, tmp, action, stress=0, skip=0., *, strategy="release", matched=False, alternate=False, update_key=None, seed_base=None, irregular=False, final_audit=False):
    import drift
    import signals
    from baselines.data import read_dataset
    from baselines.model import Model
    from evidence import TrainingSplit

    source = root/"C"/"public"
    path = source/"train.jsonl"
    raw = path.read_bytes().splitlines(keepends=True)
    original = read_dataset(path, "regression", [], extend=True)
    y = original["y"]
    # Only for defining folds in the public development data, never for prediction.
    folds = np.split(np.arange(len(y)), np.flatnonzero(np.diff(y) > 0)+1)
    if len(folds) != 4 or min(map(len, folds)) < 25:
        raise ValueError("expected four complete v4 training trajectories")
    config = json.loads((root/"C/baselines/configs/C.json").read_text())
    data = SimpleNamespace(train_path=tmp/"fit.jsonl", validation_path=source/"validation.jsonl")
    for index, held in enumerate(folds):
        other = np.setdiff1d(np.arange(len(y)), held)
        data.train_path.write_bytes(b"".join(raw[i] for i in other))
        x, target = original["x"][other, :18], y[other]
        settings = {k: config[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}
        parent = Model("regression", original["paths"], [], x, target, **settings)
        parent.meta["profile"] = "C"
        parent.fit(x, target, config["epochs"])
        train, val = drift.splits(parent, data, tmp)
        model = signals.fit(parent, train, signals.PLANS["C"][action])
        if strategy != "release":
            head = model.meta["signal_v5"]
            if not head.get("revision") or action != "A7":
                raise ValueError("ablation requires ver13 fusion")
            if "transfer" not in strategy:
                head.pop("transfer_bias", None)
            head.update(signed="signed" in strategy, gradual="fade" in strategy)
        initial = signals.measure(model, val)
        before = signals.measure(parent, val)
        if initial["rmse"] >= before["rmse"] or not signals.guard(before, initial):
            raise ValueError("first candidate failed acceptance")
        v = drift.project(model, val["x"])
        whole = held
        starts = (.05, .15, .25, .35, .45) if alternate else (0., .1, .2, .3, .4)
        for skip in (starts if matched else (skip,)):
            held = whole[round(len(whole)*skip):]
            schedules = [(held, 0), (held[np.linspace(0, len(held)-1, 25).round().astype(int)], 0)]
            # Perturb the sampling phase and validation position without changing the fitted parent.
            for rep in range(stress):
                initial_seed = (9017 if alternate else 137) if seed_base is None else seed_base
                rng = np.random.default_rng(initial_seed+100*index+rep)
                if irregular:
                    sampled = np.sort(rng.choice(held, 25, replace=False))
                else:
                    sampled = np.array([rng.choice(group) for group in np.array_split(held, 25)])
                schedules.append((sampled, rep % 5))
            for schedule, (rows, offset) in enumerate(schedules):
                active = model
                xv, yv = v, val["y"]
                scores, adopted, bias, rates, alternatives = [], [], [], [], []
                gates = []
                for stage, block in enumerate(np.array_split(rows, 5)):
                    query = original["x"][block]
                    prediction = active.predict(query)
                    bias.append(float(np.mean(prediction-y[block])))
                    if matched:
                        frozen = drift.project(model, query)
                        head = active.meta["signal_v5"]
                        if stage == 0:
                            reference = frozen[:, 0]
                        else:
                            from copy import deepcopy
                            probe = deepcopy(head)
                            if (probe.get("fleet") or {}).get("life"):
                                for transient in ("bridge", "glide", "velocity", "outlook"):
                                    probe.pop(transient, None)
                            if "bank" in probe:
                                probe["bank"][-1].pop("downstream", None)
                                if "mode" in probe["bank"][-1]:
                                    probe["bank"].pop()
                                else:
                                    probe["bank"][-1].pop("fade", None)
                            reference = drift.corrected(dict(profile="C", signal_v5=probe), frozen)
                        rates.append(float(np.mean(abs(prediction-reference) > 1.e-7)))
                    scores.append(float(np.sqrt(np.mean((prediction-y[block])**2))))
                    if stage == 4:
                        break
                    # Release after scoring, keeping each fifth observation for assessment.
                    mask = np.arange(len(block)) % 5 == offset
                    fresh, added = block[mask], block[~mask]
                    def features(ids):
                        return drift.project(model, original["x"][ids])
                    new = np.r_[np.zeros(len(yv), bool), np.ones(len(fresh), bool)]
                    xv, yv = np.vstack((xv, features(fresh))), np.r_[yv, y[fresh]]
                    check = dict(projected=True, x=xv, y=yv, new=new)
                    digest = hashlib.sha256(b"".join(raw[i] for i in added)).hexdigest()
                    update = TrainingSplit(projected=True, x=features(added), y=y[added],
                                           new=np.ones(len(added), bool), sha256=digest)
                    plans = (drift.updates("C", active.meta["signal_v5"], len(added))
                             if hasattr(drift, "updates") else drift.ADAPT["C"])
                    chosen = update_key or ("A7" if action in ("A4","A5") else action)
                    trial = signals.fit(active, update, plans[chosen])
                    a = signals.measure(active, check)
                    def evaluate(candidate):
                        if hasattr(drift, "select_update"):
                            return drift.select_update("C", active, candidate, update, a, check)[1]
                        b = signals.measure(candidate, check)
                        if hasattr(drift, "forward_review"):
                            return drift.forward_review("C", active, candidate, update, a, b)
                        ok = (drift.accept("C", a, b) if hasattr(drift, "accept")
                              else drift.gate(a, b) and signals.guard(a, b))
                        return dict(passed=bool(ok))
                    decision = evaluate(trial)
                    if matched:
                        # Counterfactuals never affect which branch is advanced.
                        future = np.array_split(rows, 5)[stage+1]
                        def loss(candidate):
                            error = candidate.predict(original["x"][future])-y[future]
                            return float(np.mean(error**2))
                        menu = {"hold": loss(active)}
                        for key, spec in plans.items():
                            alt = trial if key == chosen else signals.fit(active, update, spec)
                            verdict = decision if key == chosen else evaluate(alt)
                            accepted = verdict["passed"]
                            if "validation" in verdict:
                                gates.append(dict(verdict, stage=stage, key=key, before=menu["hold"], after=loss(alt)))
                            menu[key] = loss(alt) if accepted else menu["hold"]
                        alternatives.append(menu)
                    if decision["passed"]:
                        active = trial
                        adopted.append(stage+1)
                extra = {}
                if final_audit:
                    # Diagnostic only. Prior released rows may also have been used for
                    # updates. This measures retention, not an independent test error.
                    errors = active.predict(original["x"][rows]) - y[rows]
                    extra["retrospective"] = float(np.sqrt(np.mean(errors**2)))
                    untouched = np.array_split(rows, 5)[-1]
                    np.testing.assert_allclose(np.sqrt(np.mean(errors[-len(untouched):]**2)), scores[-1],
                                               rtol=1.e-8, atol=1.e-8)
                yield dict(**extra, fold=index, schedule=schedule, offset=offset, count=len(rows), action=action, rmse=scores, adopted_after=adopted,
                           skip=skip, update=chosen, bias=bias, rates=rates, alternatives=alternatives, strategy=strategy, gates=gates)



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("version", choices=["lora_ver7", "lora_ver8", "lab60_bgas", "lora_ver9", "lora_ver10", "lora_ver11", "lora_ver12", "lora_ver13", "lora_ver14", "lora_ver15", "lora_ver16", "lora_ver17", "lora_ver18", "lora_ver19", "lora_ver20", "lora_ver21", "lora_ver22", "lora_ver23", "lora_ver24"])
    parser.add_argument("--final-audit", action="store_true", help="also audit the selected final model on the full replay")
    parser.add_argument("--action", default="A7", choices=["A0", "A7", "A4", "A5"])
    parser.add_argument("--stress", type=int, default=0, help="additional jittered schedules per engine")
    parser.add_argument("--skip", type=float, default=0., choices=[0., .1, .2, .3, .4],
                        help="omit a fraction of the held trajectory before sampling")
    parser.add_argument("--matched", action="store_true", help="five offsets with same-parent alternatives")
    parser.add_argument("--strategy", default="release",
                        choices=["release", "thermal", "thermal_fade", "signed", "signed_fade", "transfer"])
    parser.add_argument("--irregular", action="store_true", help="unequal gaps on public train trajectories")
    parser.add_argument("--alternate", action="store_true", help="intermediate offsets and new seeds")
    parser.add_argument("--seed-base", type=int, help="independent jitter schedule")
    parser.add_argument("--update", choices=["A0", "A2", "A3", "A6", "A7"])
    args = parser.parse_args()
    if args.alternate and not args.matched:
        parser.error("alternate requires matched mode")
    if args.matched and args.version not in ("lora_ver12", "lora_ver13", "lora_ver14", "lora_ver15", "lora_ver16", "lora_ver17", "lora_ver18", "lora_ver19", "lora_ver20", "lora_ver21", "lora_ver22", "lora_ver23", "lora_ver24"):
        parser.error("matched mode requires ver12 or newer")
    archive = ROOT/"dist"/(args.version+".zip")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if f"{digest}  {archive.name}" not in (ROOT/"SHA256SUMS").read_text().splitlines():
        raise ValueError("archive mismatch")
    with tempfile.TemporaryDirectory() as td:
        with ZipFile(archive) as z:
            z.extractall(td)
        sys.path.insert(0, str(Path(td)/"src"))
        for result in replay(args.data, Path(td), args.action, args.stress, args.skip, strategy=args.strategy, matched=args.matched, alternate=args.alternate, update_key=args.update, seed_base=args.seed_base, irregular=args.irregular, final_audit=args.final_audit):
            if args.irregular:
                result["irregular"] = True
            print(json.dumps(dict(result, sha256=digest, seed_base=args.seed_base), allow_nan=False))
