"""Group-level paired summary on the same windows across archived candidates."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np


def calculate(files):
    candidates = list(files)
    data = [json.loads(path.read_bytes()) for path in files.values()]
    baseline = data[0]
    assert all([[r["key"],r["pos"]] for r in rows] == [[r["key"],r["pos"]] for r in baseline] for rows in data)
    errors = np.array([[r["error"][0][:5] for r in z] for z in data])
    assert np.isfinite(errors).all()
    arm = np.mean(errors**2,axis=2)
    score = lambda x: np.sqrt(np.mean(x,axis=-1)).round(6).tolist()
    label = lambda key: np.array([r[key] for r in baseline])
    key = label("key")
    pos = label("pos")
    active = label("interval") & label("active") & ~label("overlay")
    weak = active & (label("weak")>.5)
    novel = weak & (label("novel")>.5)
    short = novel & label("short")
    groups = dict(all=np.ones(len(baseline),bool), original=(key[:,1]==0)&(key[:,2]==0),
                  shift_only=(key[:,1]==0)&(key[:,2]!=0), fleet_only=(key[:,1]!=0)&(key[:,2]==0),
                  both=(key[:,1]!=0)&(key[:,2]!=0),active=active, weak=weak, novel=novel,
                  short=short, long=novel&~short, leading=active&(pos==0), trailing=active&(pos==4))
    for i in range(4):
        groups["device"+str(i)] = key[:,0]==i
        groups["weak_device"+str(i)] = weak & (key[:,0]==i)
        groups["short_device"+str(i)] = short & (key[:,0]==i)
    report = dict(order=candidates)
    for k,m in groups.items():
        if not m.any():
            continue
        loss = arm[:,m]
        change = np.sqrt(loss)-np.sqrt(loss[0])
        q = max(1,int(np.ceil(m.sum()*.1)))
        report[k] = dict(n=int(m.sum()),rmse=score(loss),bias=errors[:,m].mean((1,2)).round(6).tolist(),
                first_two=score(np.mean(errors[:,m,:2]**2,axis=2)),
                last_two=score(np.mean(errors[:,m,-2:]**2,axis=2)),
                best10=score(np.sort(loss)[:,:q]), worst10=score(np.sort(loss)[:,-q:]),
                worst=np.sqrt(loss.max(1)).round(6).tolist(),
                wins=(change<-1.e-8).sum(1).tolist(),losses=(change>1.e-8).sum(1).tolist(),
                worst_delta=change.max(1).round(6).tolist(),best_delta=change.min(1).round(6).tolist())
    return report


if __name__ == "__main__":
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("inputs",type=Path,nargs="+")
    args=cli.parse_args()
    print(json.dumps(calculate({str(p):p for p in args.inputs}),indent=2))
