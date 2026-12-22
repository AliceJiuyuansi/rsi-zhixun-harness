"""Check the C rate readout under changes in validation assignment.

The reference is the same fitted durable model, without its temporary
increment. Test five possible validation positions in the first release,
always measure on the next five flights. No fitting on validation rows.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench_update_v39 import bench
from bench_cold_v36 import fit_start
from bench_gas_v43 import physical, row
from baselines.data import decode_signal
import life_state


def assess(seed, head, tp, p, y, vp, vy, ids, position):
    train, val = bench.release(tp, p, y, vp, vy, [ids[position]], np.delete(ids[:5], position))
    val["projected"] = True
    before = bench.drift.measure(seed, val)
    child = bench.state.fit(seed, train, bench.state.menu38(head, 4)["A15"])
    after, verdict = bench.drift.select_update("C", seed, child, train, before, val)
    used = child if verdict["passed"] and verdict["validation"] else seed
    model = used.meta["signal_v5"]
    query = ids[5:10]
    actual = bench.state.predict(model, p[query])
    stable = model.copy()
    rate = stable.pop("renewal", {}) or {}
    active = "events" in rate
    base = bench.state.predict(stable, p[query]) if active else actual
    reference = bench.drift.score_projection(stable, val, bench.state.predict(stable, val["x"])) if active else after
    both = active and all(after[k] > reference[k]+1.e-8 for k in ("fresh_rmse", "historic_rmse"))
    loss = np.asarray([base if both else actual, (base+actual)/2. if both else actual, actual])-y[query]
    return both, active, np.mean(loss**2, axis=1), np.mean(loss, axis=1)


def report(rows):
    out = {}
    for part, subset in (("all", rows), ("both", [r for r in rows if r[0]])):
        if not subset:
            continue
        sq = np.stack([r[2] for r in subset])
        out[part] = dict(n=len(subset), active=sum(int(r[1]) for r in subset),
                         rmse=np.sqrt(sq.mean(0)).tolist(), worst=np.sqrt(sq.max(0)).tolist(),
                         bias=np.mean([r[3] for r in subset], axis=0).tolist(),
                         helps=int(np.sum(sq[:, 2] < sq[:, 0]-1.e-8)),
                         hurts=int(np.sum(sq[:, 2] > sq[:, 0]+1.e-8)))
    return out


def run(data, tmp, count, start, shifted):
    cfg = json.loads((data/"C/baselines/configs/C.json").read_bytes())
    source = data/"C/public/train.jsonl"
    raw = source.read_bytes().splitlines(keepends=True)
    full, audit = (bench.read_dataset(path, "regression", [], extend=True)
                   for path in (source, source.with_name("validation.jsonl")))
    assert set(full["ids"]).isdisjoint(audit["ids"])
    groups = [[] for _ in range(5)]
    for d, held in enumerate(bench.state.sections(full["y"])):
        parent, train = fit_start(tmp, raw, np.setdiff1d(np.arange(len(raw)), held), cfg)
        seed = bench.state.fit(parent, train, bench.state.COLD38["A16"])
        head = seed.meta["signal_v5"]
        vp = bench.distill_v32.validation(seed, audit["x"])
        y = full["y"][held]
        signals = [full["x"][held]]
        if shifted:
            z = life_state._flight(head, train["x"])-head["mean"]
            sy = train["y"]
            centers = np.stack([np.median(z[g[sy[g] > .75*sy[g].max()]], axis=0)
                                for g in bench.state.sections(sy)])
            inputs = [json.loads(raw[i])["inputs"] for i in held]
            pairs = [(v, decode_signal(v)) for v in inputs]
            signals = []
            for direction in centers-centers.mean(0):
                for scale in (-1., 1.):
                    factor = physical(scale*direction)
                    signals.append(np.vstack([row(v, s, factor) for v, s in pairs]))
        for x in signals:
            tp = bench.state.project(seed, x)
            p = bench.distill_v32.validation(seed, x)
            for key, ids in bench.plans(len(y), d, range(start, start+count)):
                if key.isdigit():
                    for position in range(5):
                        groups[position].append(assess(seed, head, tp, p, y, vp, audit["y"], ids, position))
    return dict(columns=["reject_both", "half_both", "deployed"], start=start, shifted=shifted,
                total=report(sum(groups, [])), positions=[report(g) for g in groups])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("--count", type=int, default=60)
    cli.add_argument("--start", type=int, default=440001)
    cli.add_argument("--shifted", action="store_true")
    args = cli.parse_args()
    with TemporaryDirectory() as tmp:
        print(json.dumps(run(args.data, Path(tmp), args.count, args.start, args.shifted),
                         indent=2, allow_nan=False))
