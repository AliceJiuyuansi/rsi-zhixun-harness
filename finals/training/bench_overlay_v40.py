"""Training-device replay for the provisional C readout, on ver39 or ver40.

Run the identical script on each checkout. Only the public training devices
are used for fitting and forward test windows. Public validation is supplied
to acceptance gates, never to the training functions. Fixed actions isolate
the industrial model from the choice policy. This is not an SDK replay.
"""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json

import numpy as np

from bench_update_v39 import bench, SEEDS


def fold(parent, projection, device, seeds):
    tp, sp, y, vp, vy = projection
    out = []
    for mode, ids in bench.plans(len(y), device, seeds):
        current = parent
        pending, checks, errors, choices, temporary = [], [], [], [], []
        blocks = ids.reshape(5, 5)
        for b, q in zip(blocks[:-1], blocks[1:], strict=True):
            checks.append(b[0])
            pending.extend(b[1:])
            train, val = bench.release(tp, sp, y, vp, vy, checks, pending)
            val["projected"] = True
            before = bench.drift.measure(current, val)
            old = current.meta["signal_v5"]
            action = "A15" if "posterior" not in old else "A10"
            child = bench.state.fit(current, train, bench.state.menu38(old, len(pending))[action])
            after, verdict = bench.drift.select_update("C", current, child, train, before, val)
            if verdict["passed"] and verdict["validation"]:
                current = child
                if "posterior" in current.meta["signal_v5"]:
                    pending.clear()
                np.testing.assert_allclose(after["rmse"], bench.drift.measure(current, val)["rmse"],
                                           atol=1.e-7, rtol=0.)
            head = current.meta["signal_v5"]
            pred = bench.state.predict(head, sp[q])
            one = [bench.state.predict(head, row[None])[0] for row in sp[q]]
            np.testing.assert_allclose(pred, one, atol=1.e-8, rtol=0.)
            errors.append((pred-y[q]).tolist())
            choices.append([action, verdict["reason"]])
            temporary.append("posterior" not in head and bool(head.get("renewal")))
        out.append(dict(device=device, mode=mode, errors=errors, choices=choices, overlay=temporary))
    return out


def summary(rows):
    group = {}
    parts = {"fixed": set(), "paired": set(SEEDS), "repeat": set(range(64191, 64231)),
             "old_extra": set(range(991001, 991101)), "extra": set(range(401000, 401100)),
             "all_random": None}
    for name, seeds in parts.items():
        selection = [r for r in rows if (
            (seeds is None or int(r["mode"]) in seeds) if r["mode"].isdigit() else name == "fixed")]
        if not selection:
            continue
        err = np.array([r["errors"] for r in selection])
        devices = np.array([r["device"] for r in selection])
        overlay = np.array([r["overlay"] for r in selection])
        group[name] = dict(count=len(err), rmse_s2_s5=np.sqrt(np.mean(err**2, axis=(0, 2))).tolist(),
                           bias_s2=float(err[:, 0].mean()),
                           worst_s2=float(np.sqrt(np.max(np.mean(err[:, 0]**2, axis=1)))),
                           by_device={str(d): float(np.sqrt(np.mean(err[devices == d, 0]**2)))
                                      for d in np.unique(devices)},
                           overlay=overlay.sum(axis=0).tolist())
    return group


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--strict-history", action="store_true",
                     help="isolate the effect of cadence-aware approval using the older 4% cap")
    cli.add_argument("--device", type=int, choices=range(4))
    cli.add_argument("--seeds", type=int, nargs="+",
                     default=SEEDS+tuple(range(64191, 64231))+tuple(range(991001, 991101))
                     +tuple(range(401000, 401100)))
    args = cli.parse_args()
    if args.strict_history:
        import renew_v36
        limits = renew_v36.limits
        renew_v36.limits = lambda m, info, **_: limits(m, info)
    args.cold = "A16"
    with TemporaryDirectory() as tmp, patch.dict(bench.state.COLD36, bench.state.COLD38), \
            patch.object(bench, "fold", fold), patch.object(bench, "summary", summary):
        result = bench.run(args, Path(tmp))
    with args.output.open("x") as stream:
        json.dump(result, stream, allow_nan=False)
    print(json.dumps(result["summary"], allow_nan=False))
