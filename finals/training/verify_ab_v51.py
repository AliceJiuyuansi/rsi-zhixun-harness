"""Check the live ver51 A/B traces normalized by check_ab_v23.worker."""
from argparse import ArgumentParser
import json
from pathlib import Path
from zipfile import ZipFile

from eval_live_v34 import archive, sampler, validate_calls
from replay_transfer import ROOT


def read(path):
    return json.loads(path.read_bytes())


def check(previous, run):
    assert read(previous/"summary.json")["archive"] == "2cdac84fc2247443f87fa3c21912b25dc5409e4a8e612ae39d50e2a5911f3f17"
    current = run/"ab-live"
    result = {}
    uri = sampler(run/"weights.json")
    assert read(current/"summary.json")["archive"] == archive("51")
    with ZipFile(ROOT/"dist/lora_ver51.zip") as z:
        assert b'VERSION = "lora_ver51"' in z.read("src/decision.py")
    calls = [json.loads(line) for line in (current/"calls.jsonl").read_text().splitlines()]
    assert len(calls) == 20
    a, b = [read(folder/"private.json") for folder in (current, previous)]
    # The normalized worker strips policy before comparing different ZIPs.
    # Recover only the version from the checked source for state_ok.
    steps = [r for task in "AB" for r in a[task]["rounds"]]
    assert all(r.get("policy", "lora_ver51") == "lora_ver51" for r in steps)
    validate_calls(calls, [dict(r, policy="lora_ver51") for r in steps], uri)
    for task, n in (("A", 475), ("B", 390)):
        x, y = a[task], b[task]
        u, v = x["rounds"], y["rounds"]
        assert x["samples"] == y["samples"] == n and len(u) == len(v) == 10
        assert all(r["dataset"] == task and not r["fallback_reason"] for r in u)
        assert len(x["predictions"]) == len(y["predictions"]) == 5
        same = {k: [r[k] for r in u] == [r[k] for r in v]
                for k in ("choice", "checkpoint", "model_adopted", "train_sha256", "validation_sha256")}
        same["predictions"] = x["predictions"] == y["predictions"]
        result[task] = dict(samples=n, same=same, unchanged=all(same.values()),
                            actions=[r["choice"] for r in u],
                            adopted=[r["round"] for r in u if r["model_adopted"]])
    return result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("previous", type=Path)
    cli.add_argument("run", type=Path)
    print(json.dumps(check(**vars(cli.parse_args())), indent=2))
