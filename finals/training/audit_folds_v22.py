"""Validate live paired C calls, one held training device per fold."""
from argparse import ArgumentParser
import json
from state_check_v36 import state_ok
from pathlib import Path

import numpy as np

from report_v17 import lines, load, digest
from replay_transfer import ROOT


def audit(folder, weights, versions=(21, 22)):
    uri = load(weights)["uri"]
    result = {}
    reference = {}
    for v in versions:
        version = f"lora_ver{v}"
        archive = digest(ROOT/"dist"/(version+".zip"))
        assert f"{archive}  {version}.zip" in (ROOT/"SHA256SUMS").read_text().splitlines()
        reports = []
        for i in range(4):
            sub = folder/f"v{v}-{i}"
            sdk = sub/"sdk"
            assert (sdk/"zip.sha256").read_text() == archive
            split, = lines(sdk/"fold.jsonl")
            calls, rounds = lines(sub/"calls.jsonl"), lines(sdk/"rounds.jsonl")
            scores = lines(sdk/"scores.jsonl")
            final, = lines(sdk/"last.jsonl")
            assert split["held_device"] == i and len(rounds) == len(calls) == 10
            assert [r["n"] for r in scores] == [5]*5 and final["n"] == 25
            pair = (split, rounds[0]["parent_sha256"],
                    [(r["train_sha256"], r["validation_sha256"]) for r in rounds])
            if pair != reference.setdefault(i, pair):
                raise ValueError("different training data, validation release or starting parent")
            for k, (r, c) in enumerate(zip(rounds, calls, strict=True)):
                assert r["policy"] == version and state_ok(r) and len(r["results"]) <= 1
                assert c["model"] == uri and not c.get("replayed")
                d, = r["calls"]
                assert d["raw"] == c["raw"][:600]
                assert d["observation"] == json.loads(c["messages"][-1]["content"])
                if k:
                    assert r["parent_id"] == rounds[k-1]["selected_id"]
                if r["model_adopted"]:
                    assert not r["fallback_reason"] and d["choice"] == r["choice"]
            reports.append(dict(fold=i, first=rounds[0]["choice"], final=final["rmse"],
                                stages=[r["rmse"] for r in scores],
                                adopted=[r["round"] for r in rounds if r["model_adopted"]],
                                fallback=sum(bool(r["fallback_reason"]) for r in rounds),
                                tokens=sum(c["input"]+c["output"] for c in calls)))
        error = np.array([r["stages"] for r in reports])
        result[version] = dict(sha256=archive, folds=reports, pooled=np.sqrt(np.mean(error**2)),
                               stages=np.sqrt(np.mean(error**2, axis=0)).tolist(),
                               final=np.sqrt(np.mean([r["final"]**2 for r in reports])),
                               worst=float(error.max()), per_device=np.sqrt(np.mean(error**2, axis=1)).tolist(),
                               omit=[np.sqrt(np.mean(np.delete(error, i, axis=0)**2)) for i in range(4)],
                               fallback=sum(r["fallback"] for r in reports), tokens=sum(r["tokens"] for r in reports))
    return result


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("weights", type=Path)
    cli.add_argument("--versions", nargs="+", type=int, default=(21, 22))
    args = cli.parse_args()
    print(json.dumps(audit(args.folder, args.weights, args.versions), allow_nan=False, indent=2))
