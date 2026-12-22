"""Oracle or sampler-selected S2 replay. Every query uses one sample only.

Before selection, compare T01 rate against the three independent source
trajectory estimators. In blind mode replay each permitted action with
its full admission gate, then select with a frozen sampler in a second
process. Only the training-derived summary is sent to that process.
"""
from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np

from panel_v52 import atlas, panel, plans, selector
from evaluate_v15 import service

ds, bench = panel.ds, panel.bench
CASES = {"next": (5271319, 4), "independent": (6181367, 3), "blind": (9575361, 5), "confirm": (12051479, 5),
         "reserved": (15793619, 6)}


def fold(args):
    data, device, mode = args
    start, count = CASES[mode]

    def schedule(n, d, seeds):
        for seed in seeds:
            t, q = plans(n, d, seed, mode)
            yield str(seed), np.r_[t[0], q[1]]

    def evaluate(model, arrays, key, ids, position):
        if mode in ("blind", "confirm", "reserved") and (key[1] or key[2] > 2 or position not in (0, 3)):
            return None
        tp, sp, y, vp, vy = arrays
        seen = np.delete(ids[:5], position)
        assert len(set(ids[:10])) == 10
        t, v = bench.release(tp, sp, y, vp, vy, [ids[position]], seen)
        v["projected"] = True
        before = bench.drift.measure(model, v)
        h = model.meta["signal_v5"]
        x, target = atlas.batch(t)
        curves, noise = np.asarray(h["atlas52"]), max(.001, h["noise"])
        points, labels = sp[ids[5:10]], y[ids[5:10]]
        profile = atlas.fit(curves, x, target, noise)

        def mse(forecast):
            return float(np.mean((forecast-labels)**2))

        def admitted(spec):
            child = ds.fit(model, t, spec)
            metrics, verdict = bench.drift.select_update("C", model, child, t, before, v)
            keep = verdict["passed"] and verdict["validation"]
            if keep:
                np.testing.assert_allclose(metrics["rmse"], bench.drift.measure(child, v)["rmse"],
                                           rtol=0., atol=1.e-8)
            head = child.meta["signal_v5"] if keep else h
            return mse(ds.predict(head, points)), verdict.get("atlas52", {}).get("gain", 0.)

        base, _ = admitted(ds.menu38(h, 4)["A15"])
        raw = [base]+[mse(atlas.estimate(profile, points, k)) for k in atlas.MODES.values()]
        row = dict(key=key+[position], raw=raw)
        if mode in ("blind", "confirm", "reserved"):
            ctx = atlas.evidence(curves, x, target, noise, h["typical"])
            loss = {"A15": base, "A8": mse(ds.predict(h, points))}
            gains = {"A15": 0., "A8": 0.}
            for action, spec in atlas.SPECS.items():
                loss[action], gains[action] = admitted(spec)
            row.update(ctx=ctx, loss=loss, gains=gains)
        return row

    fn = schedule if mode == "independent" else bench.plans
    with patch.object(panel, "evaluate", evaluate), patch.object(bench, "plans", fn):
        return [r for r in panel.run_one((data, device, start, count)) if r]


def choose(args, rows):
    args.policy, args.version = "live", "v52"
    expected = json.loads(args.weights.read_bytes())["uri"]
    calls = args.output.with_suffix(".calls.jsonl")
    prompts = [selector.transfer_messages(atlas.observation(r["ctx"])) for r in rows]
    unique = list(dict.fromkeys(map(selector.dump, prompts)))
    saved = {}
    if calls.exists():
        for line in calls.read_text().splitlines():
            reply = json.loads(line)
            assert reply["model"] == expected
            saved[selector.dump(reply["messages"])] = reply
    missing = [p for p in unique if p not in saved]
    if missing:
        with service(args) as proc, calls.open("a") as out:
            for j in range(0, len(missing), 8):
                batch = missing[j:j+8]
                print(json.dumps(list(map(json.loads, batch))), file=proc.stdin, flush=True)
                for key in batch:
                    record = json.loads(proc.stdout.readline())
                    assert record["model"] == expected and selector.dump(record["messages"]) == key
                    print(json.dumps(record), file=out, flush=True)
                    saved[key] = record
    actions = []
    for row, msg in zip(rows, prompts, strict=True):
        obs = atlas.observation(row["ctx"])
        mapping = {selector.names(obs)[k]: k for k in obs["choices"]}
        label, why = selector.parse_method(saved[selector.dump(msg)]["raw"], mapping)
        assert not why, why
        actions.append(mapping[label])
    return actions, len(unique)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("mode", choices=CASES)
    for key in ("weights", "tokenizer", "python"):
        cli.add_argument("--"+key, type=Path)
    cli.add_argument("--execute", action="store_true")
    args = cli.parse_args()
    if args.execute:
        assert args.mode in ("blind", "confirm", "reserved") and args.weights
        rows = json.loads(args.output.read_bytes())
    else:
        with ProcessPoolExecutor(4) as pool:
            rows = sum(pool.map(fold, [(args.data, d, args.mode) for d in range(4)]), [])
        with args.output.open("x") as out:
            json.dump(rows, out, allow_nan=False)
    loss = np.array([r["raw"] for r in rows])
    result = dict(n=len(rows), rmse=np.sqrt(loss.mean(0)).tolist(),
                  oracle=float(np.sqrt(loss.min(1).mean())))
    if args.execute:
        actions, size = choose(args, rows)
        values = np.array([r["loss"][a] for r, a in zip(rows, actions)])
        active = sum(r["gains"][a] > 0. for r, a in zip(rows, actions))
        result.update(actions=Counter(actions), calls=size, admitted=active,
                      served=float(np.sqrt(values.mean())),
                      fixed={k: float(np.sqrt(np.mean([r["loss"][k] for r in rows])))
                             for k in atlas.SPECS})
    print(json.dumps(result, indent=2))
