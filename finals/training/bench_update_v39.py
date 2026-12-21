"""C first-release paired ablation with one cold model and four training folds.

Use only public training devices as held-out response trajectories. Public
validation rows are passed only to the model selection gates. This script
isolates three first-release readouts. It is not an SDK or sampler replay.
"""
from argparse import ArgumentParser
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import bench_renew_v36 as bench
import rate_v38
import update_v39 as event

SEEDS = (32117, 32147, 32189, 741803, 1269971, 5689223, 5100347, 7200593, 9300679)
ARMS = ("arrival", "continuous", "events")


def trial(seed, projection, ids, arm):
    tp, sp, y, vp, vy = projection
    chunks = ids.reshape(5, 5)
    pending, checks, loss, first = [], [], [], {}
    current = seed
    initial = bench.arrival.SPECS["A14"] if arm == "arrival" else event.SPECS["A15"]
    # For diagnostic isolation, follow the same local policy on subsequent
    # releases even if the first release did not change the deployed parent.
    for step, (batch, target) in enumerate(zip(chunks[:-1], chunks[1:], strict=True)):
        checks.append(batch[0])
        pending.extend(batch[1:])
        train, val = bench.release(tp, sp, y, vp, vy, checks, pending)
        before = bench.drift.measure(current, val)
        action = initial if not step else bench.state.ADAPT["A9"]
        child = bench.state.fit(current, train, action)
        after, decision = bench.drift.select_update("C", current, child, train, before, val)
        adopted = bool(decision["passed"] and decision["validation"])
        if adopted:
            current = child
            pending.clear()
            actual = bench.drift.measure(current, val)
            np.testing.assert_allclose(after["rmse"], actual["rmse"], atol=1.e-8, rtol=0.)
        h = current.meta["signal_v5"]
        if not step:
            active = h.get("renewal") or {}
            first = dict(adopted=adopted, readout=active.get("kind"), events="events" in active,
                         gain=active.get("gain"))
            if arm == "events" and "active" in decision.get("rate", {}):
                if first["events"] != decision["rate"]["active"]:
                    raise ValueError("event audit differs from active readout")
        pred = bench.state.predict(h, sp[target])
        one = [bench.state.predict(h, row[None])[0] for row in sp[target]]
        np.testing.assert_allclose(pred, one, atol=1.e-9, rtol=0.)
        loss.append((pred-y[target]).tolist())
    return dict(first=first, errors=loss)


def fold(seed, projection, device, seeds):
    records = []
    route = bench.state._layer

    def legacy(method):
        return rate_v38 if method == "rate" else route(method)

    for mode, ids in bench.plans(len(projection[2]), device, seeds):
        row = dict(device=device, mode=mode)
        for name in ARMS:
            with patch.object(bench.state, "_layer", legacy if name == "continuous" else route):
                row[name] = trial(seed, projection, ids, name)
        records.append(row)
    return records


def summary(records):
    report = {}
    for kind, match in (("fixed", lambda s: not s.isdigit()),
                        ("paired", lambda s: s.isdigit() and int(s) in SEEDS),
                        ("additional", lambda s: s.isdigit() and int(s) not in SEEDS)):
        rows = [r for r in records if match(r["mode"])]
        if not rows:
            continue
        group = report[kind] = dict(count=len(rows))
        devices = np.asarray([r["device"] for r in rows])
        for name in ARMS:
            error = np.asarray([r[name]["errors"] for r in rows])
            loss = np.mean(error**2, axis=2)
            group[name] = dict(rmse_s2_s5=np.sqrt(loss.mean(0)).tolist(),
                               bias_s2=float(error[:, 0].mean()),
                               worst_s2=float(np.sqrt(loss[:, 0].max())),
                               device_s2=[float(np.sqrt(loss[devices == d, 0].mean()))
                                          for d in np.unique(devices)],
                               events=sum(r[name]["first"]["events"] for r in rows))
    return report


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--device", type=int, choices=range(4))
    cli.add_argument("--seeds", type=int, nargs="+", default=SEEDS+tuple(range(64191, 64231)))
    cli.add_argument("--cold", choices=("A12", "A16"), default="A16")
    args = cli.parse_args()
    with TemporaryDirectory() as tmp, patch.dict(bench.state.COLD36, bench.state.COLD38), \
            patch.object(bench, "fold", fold), patch.object(bench, "summary", summary):
        result = bench.run(args, Path(tmp))
    with args.output.open("x") as stream:
        json.dump(result, stream, allow_nan=False)
    print(json.dumps(result["summary"], allow_nan=False))
