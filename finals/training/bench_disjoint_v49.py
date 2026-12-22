"""Device-held-out C replay with separate adaptation and scoring streams.

The three arrival processes are alternative assumptions about deployment.
Neither is a claim about the hidden schedule. No scoring row can enter
adaptation or validation. Only the original training file supplies devices.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench_release_v44 import bench, ds, fit_start, life_state, read_dataset, row, decode_signal, physical


def plans(n, device, seed, mode):
    rng = np.random.default_rng([seed, device, 49])
    if mode == "blocks":
        # Divide life into five epochs before sampling disjoint streams.
        blocks = np.stack([rng.choice(ix, 10, replace=False) for ix in np.array_split(np.arange(n), 5)])
    elif mode == "ordered":
        # Random release times, pooled and ordered before splitting.
        seq = np.sort(rng.choice(n, 50, replace=False)).reshape(5, 10)
        blocks = np.stack([rng.permutation(r) for r in seq])
    elif mode == "independent":
        # Two individually chronological streams. They can overlap in age.
        seq = rng.choice(n, 50, replace=False).reshape(2, 25)
        train, score = np.sort(seq, axis=1).reshape(2, 5, 5)
        blocks = np.column_stack((train, score))
    else:
        raise ValueError(mode)
    assert len(np.unique(blocks)) == 50
    return np.sort(blocks[:, :5], axis=1), np.sort(blocks[:, 5:], axis=1)


def run(model, proj, device, seed, mode):
    tp, sp, y, vp, vy = proj
    adapt, test = plans(len(y), device, seed, mode)
    assert not np.intersect1d(adapt, test).size
    current = model
    errors, history, pending, decisions = [], [], [], []
    info = {}
    for i, target in enumerate(test):
        h = current.meta["signal_v5"]
        errors.append((ds.predict(h, sp[target])-y[target]).tolist())
        if i == len(test)-1:
            break
        batch = adapt[i]
        idx = (seed+i) % len(batch)
        history.append(batch[idx])
        pending.extend(np.delete(batch, idx))
        t, v = bench.release(tp, sp, y, vp, vy, history, pending)
        v["projected"] = True
        before = bench.drift.measure(current, v)
        action = "A15" if "posterior" not in h else "A10"
        child = ds.fit(current, t, ds.menu38(h, len(pending))[action])
        after, verdict = bench.drift.select_update("C", current, child, t, before, v)
        ok = bool(verdict["passed"] and verdict["validation"])
        if not i:
            rate = verdict.get("rate", {})
            info = dict(weak=rate.get("weak_route", 0.) > .5,
                        short=bool(rate.get("short_life")), overlay=bool(rate.get("overlay")),
                        active=bool(rate.get("active")))
            chosen = (child if ok else current).meta["signal_v5"]
            temporary = chosen.get("renewal") or {}
            enabled = "transition49" in temporary
            assert enabled == bool(ok and rate.get("transition_active"))
            info.update(transition=enabled, recovery=bool(enabled and rate.get("transition_recovery")),
                        changed=0, overlap_changed=0, fleet_changed=0)
            if enabled:
                # Independent instrumentation. This is the first batch to
                # be scored by the accepted state. No fitting or selection.
                points = sp[test[1]]
                actual = ds.predict(chosen, points)
                prior = {k: item for k, item in temporary.items() if k != "transition49"}
                old = ds.predict(dict(chosen, renewal=prior), points)
                info["changed"] = int(np.count_nonzero(abs(actual-old) > 1.e-7))
                for component in ("overlap", "fleet"):
                    if component in temporary["transition49"]:
                        without = {k: item for k, item in temporary["transition49"].items()
                                   if k != component}
                        alt = dict(chosen, renewal=dict(prior, transition49=without))
                        delta = actual-ds.predict(alt, points)
                        info[component+"_changed"] = int(np.count_nonzero(abs(delta) > 1.e-7))
        if ok:
            current = child
            if "posterior" in current.meta["signal_v5"]:
                pending.clear()
            np.testing.assert_allclose(after["rmse"], bench.drift.measure(child, v)["rmse"],
                                       atol=1.e-8, rtol=0.)
        decisions.append([action, ok])
    final = ds.predict(current.meta["signal_v5"], sp[test.ravel()])
    return dict(plan=sha256(np.r_[adapt, test].astype("<i8").tobytes()).hexdigest(),
                errors=errors, info=info, choices=decisions,
                final=float(np.mean((final-y[test.ravel()])**2)))


def fold(task):
    data, d, seed, count = task
    path = data/"C/public/train.jsonl"
    cfg = json.loads((data/"C/baselines/configs/C.json").read_bytes())
    raw = path.read_bytes().splitlines(keepends=True)
    full, val = [read_dataset(f, "regression", [], extend=True)
                 for f in (path, path.with_name("validation.jsonl"))]
    assert set(full["ids"]).isdisjoint(val["ids"])
    held = ds.sections(full["y"])[d]
    with TemporaryDirectory() as tmp:
        parent, train = fit_start(Path(tmp), raw, np.setdiff1d(np.arange(len(raw)), held), cfg)
        m = ds.fit(parent, train, ds.COLD38["A16"])
    h = m.meta["signal_v5"]
    z = life_state._flight(h, train["x"])-h["mean"]
    ty = train["y"]
    center = np.stack([np.median(z[ix[ty[ix] > .75*ty[ix].max()]], axis=0)
                       for ix in ds.sections(ty)])
    center -= center.mean(0)
    rng = np.random.default_rng([seed, d, 124])
    changes = [np.zeros(12)]
    for strength in (.75, 1.5):
        c = rng.normal(size=len(center))
        direction = strength*(c/np.linalg.norm(c))@center
        changes.extend((direction, -direction))
    vp = bench.distill_v32.validation(m, val["x"])
    inputs = [json.loads(raw[i])["inputs"] for i in held]
    obs = [(v, decode_signal(v)) for v in inputs]
    rows = []
    for j, shift in enumerate(changes):
        x = np.stack([row(v, s, physical(shift)) for v, s in obs])
        proj = ds.project(m, x), bench.distill_v32.validation(m, x), full["y"][held], vp, val["y"]
        for s in range(seed, seed+count):
            for mode in ("blocks", "ordered", "independent"):
                result = run(m, proj, d, s, mode)
                rows.append(dict(key=[d, j, s, mode], **result))
    return rows


def compare(old, new):
    assert [(r["key"], r["plan"]) for r in old] == [(r["key"], r["plan"]) for r in new]
    errors = np.array([[r["errors"] for r in rows] for rows in (old, new)])
    np.testing.assert_allclose(errors[0, :, 0], errors[1, :, 0], atol=1.e-9, rtol=0.)
    assert np.isfinite(errors).all()
    final = np.array([[r["final"] for r in rows] for rows in (old, new)])
    loss = np.mean(errors**2, axis=3)
    report = {}
    def summarize(name, mask):
        m = np.asarray(mask)
        n = int(m.sum())
        if not n:
            return
        e = np.sqrt(loss[:, m, 1])
        delta = e[1]-e[0]
        tail = np.sort(e, axis=1)[:, -int(np.ceil(.1*n)):]
        report[name] = dict(n=n, rmse=np.sqrt(loss[:, m].mean(1)).round(6).tolist(),
                            final=np.sqrt(final[:, m].mean(1)).round(6).tolist(),
                            s2_wins=int((delta < -1.e-8).sum()), s2_losses=int((delta > 1.e-8).sum()),
                            s2_bias=errors[:, m, 1].mean((1, 2)).round(6).tolist(),
                            s2_tail=np.sqrt((tail**2).mean(1)).round(6).tolist(),
                            s2_worst=e.max(1).round(6).tolist())
    summarize("all", [True]*len(old))
    for j in ("independent", "ordered", "blocks"):
        summarize(j, [r["key"][3] == j for r in old])
    for i in range(4):
        summarize("device"+str(i), [r["key"][0] == i for r in old])
    for k in ("weak", "short", "overlay", "active"):
        summarize(k, [r["info"][k] for r in old])
    summarize("original", [r["key"][1] == 0 for r in old])
    summarize("shift", [r["key"][1] != 0 for r in old])
    # Group definitions above use the reference only. Count effects on
    # the new state separately from those pre-existing subgroups.
    if all("transition" in row["info"] for row in new):
        report["effects"] = {k: sum(row["info"][k] for row in new)
                             for k in ("transition", "recovery", "changed",
                                       "overlap_changed", "fleet_changed")}
        report["effects"]["scored"] = 5*len(new)
    return report


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--reference", type=Path)
    cli.add_argument("--seed", type=int, default=24973203)
    cli.add_argument("--count", type=int, default=12)
    cli.add_argument("--workers", type=int, default=4)
    args = cli.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = sum(pool.map(fold, [(args.data, d, args.seed, args.count) for d in range(4)]), [])
    assert len(rows) == 60*args.count
    with args.output.open("x") as stream:
        json.dump(rows, stream, allow_nan=False)
    if args.reference:
        print(json.dumps(compare(json.loads(args.reference.read_bytes()), rows), indent=2, allow_nan=False))
