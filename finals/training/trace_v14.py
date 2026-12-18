"""Write a team-only CSV tying the service output to actual adoption and future loss."""
import argparse
import csv
import json
from pathlib import Path
import sys

from compare_v14 import lines


def trace(folder):
    sdk = folder/"sdk"
    scores = {(r["task"], r["stage"]): r for r in lines(sdk/"scores.jsonl")}
    rounds = lines(sdk/"rounds.jsonl")
    calls = lines(folder/"calls.jsonl")
    assert len(calls) == len(rounds)
    for i, (call, r) in enumerate(zip(calls, rounds)):
        task = r["dataset"]
        action = r["choice"]
        result = r["results"].get(action, {})
        stage = (r["round"]+1)//2
        metric = scores[task, stage]
        cue, = r["calls"]
        adopted = r["model_adopted"]
        assert call["raw"][:600] == cue["raw"]
        if i+1 < len(rounds) and rounds[i+1]["dataset"] == task:
            assert r["selected_id"] == rounds[i+1]["parent_id"]
        yield dict(run=folder.name, model=call["model"], task=task, stage=stage,
                   round=r["round"], parent=r["parent_sha256"], prompt=cue["input_sha256"],
                   raw=json.dumps(call["raw"], ensure_ascii=False), parsed=cue["choice"],
                   fallback=cue["fallback"], spec=json.dumps(result.get("spec")),
                   steps=r["completed_trial_steps"], kind=result.get("update_kind"),
                   correction=json.dumps(result.get("correction")),
                   val_before=r["before"], val_trial=result.get("value"),
                   outcome=r["outcome"], adopted=adopted, selected=r["selected_id"],
                   phase_metric=metric.get("rmse", metric.get("macro_f1")),
                   tokens=call["input"]+call["output"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    rows = [r for d in args.folders for r in trace(d)]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
