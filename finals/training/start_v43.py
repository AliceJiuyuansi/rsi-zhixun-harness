"""Test both cold strategies using the verified ZIP and a four-engine public starter.

Training data alone determines the fit. The complete public validation set
is scored after fitting for model selection and SDK consistency. The optional
sampling request uses the ordinary launch prompt only.
"""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from cold_v33 import serve, weights
from evaluate_v15 import service
from replay_transfer import ROOT


def run(args, tmp):
    archive = ROOT/"dist/lora_ver43.zip"
    stamp = sha256(archive.read_bytes()).hexdigest()
    assert f"{stamp}  {archive.name}" in (ROOT/"SHA256SUMS").read_text().splitlines()
    with ZipFile(archive) as z:
        z.extractall(tmp)
    sys.path.insert(0, str(tmp/"src"))
    # Import packaged modules before loading any development helpers.
    from baselines.data import read_dataset
    import contest_submission, decision, device_state as state, drift, selector, signals
    from bench_cold_v36 import fit_start
    from panel_v34 import message
    sys.path.insert(0, str(tmp/"src"))
    for module in (contest_submission, selector, decision, state, signals, drift):
        assert Path(module.__file__).is_relative_to(tmp/"src")
    assert decision.VERSION == "lora_ver43"
    train = args.data/"C/public/train.jsonl"
    audit = train.with_name("validation.jsonl")
    raw = train.read_bytes().splitlines(keepends=True)
    cfg = json.loads((args.data/"C/baselines/configs/C.json").read_bytes())
    parent, fit = fit_start(tmp, raw, np.arange(len(raw)), cfg)
    fit["new"] = np.ones(len(raw), dtype=bool)
    val = read_dataset(audit, "regression", [], extend=True)
    assert set(fit["ids"]).isdisjoint(val["ids"])
    before = signals.measure(parent, val)
    obs = message(parent, fit, before)
    msg = selector.transfer_messages(obs)
    result = dict(archive=stamp, train=len(raw), validation=len(val["y"]),
                  prompt=sha256(selector.dump(msg).encode()).hexdigest())
    if args.execute:
        from fit_v40 import check as check_transfer
        from fit_v40 import stamp as registered, FINAL
        check_transfer(json.loads((args.weights.parent/"config.json").read_bytes())["archive"], registered(FINAL))
        uri = json.loads(args.weights.read_bytes())["uri"]
        with service(args) as proc:
            print(json.dumps([msg]), file=proc.stdin, flush=True)
            reply = json.loads(proc.stdout.readline())
            assert reply["model"] == uri and reply["messages"] == msg
        result["reply"] = reply
    rows = list(map(json.loads, audit.read_bytes().splitlines()))
    for key, spec in state.COLD38.items():
        m = state.fit(parent, fit, spec)
        from censor_v40 import select
        projected = dict(val, x=drift.project(m, val["x"], serving=True),
                         new=np.zeros(len(val["y"]), dtype=bool), projected=True)
        after = select(m, projected, before)
        dest = tmp/key/"model.npz"
        dest.parent.mkdir()
        m.save(dest)
        pred = serve(dest, rows)
        projected = drift.corrected(m.meta, drift.project(m, val["x"], serving=True))
        np.testing.assert_allclose(projected, pred, atol=1.e-8, rtol=0.)
        error = pred-val["y"]
        result[key] = dict(accepted=bool(after["rmse"] < before["rmse"] and signals.guard(before, after)),
                           rmse=float(np.sqrt(np.mean(error**2))),
                           uniform=float(np.sqrt(weights(len(error))["uniform"] @ (error**2))))
    return result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    for name in ("weights", "python", "tokenizer"):
        cli.add_argument("--"+name, type=Path)
    cli.add_argument("--execute", action="store_true", help="one billed startup strategy request")
    cli.set_defaults(policy="live", version="43")
    with TemporaryDirectory() as folder:
        print(json.dumps(run(cli.parse_args(), Path(folder)), indent=2))
