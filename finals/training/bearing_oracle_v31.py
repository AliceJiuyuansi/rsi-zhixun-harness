"""Paired IMS pilots. Fit only public train prefixes, score unseen releases after predicting."""
from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HOLD = "A8"
PANEL = {}
TRACES = []
SEED = 3131


def score(y, p):
    return float(np.sqrt(np.mean(np.square(y-p))))


def digest(b):
    return sha256(b).hexdigest()


def store_row(split, obs, risks, parent, context):
    import selector
    obs = selector.small(dict(obs, task="B", word=True, compact=True, route=True, robust=True))
    prompt = digest(selector.dump(selector.transfer_messages(obs)).encode())
    if prompt in PANEL:
        return
    best = min(risks, key=risks.get)
    if risks[best] >= .99*risks[HOLD]:
        best = HOLD
    PANEL[prompt] = dict(id="ims-"+prompt[:20], task="B", prompt=prompt, split=split, obs=obs,
                         label=best, effective=risks, parent=parent, origin=context)


def build_parent(data, fit, cfg, paths):
    from baselines.model import Model
    x, y = data
    params = {k: cfg[k] for k in ("hidden", "batch_size", "learning_rate", "seed")}
    m = Model("regression", paths, [], x[fit, :8], y[fit], **params)
    m.meta["profile"] = "B"
    m.fit(x[fit, :8], y[fit], cfg["epochs"])
    return m


def start(data, cfg, paths, cut, width, split, forward=False):
    """An internal prefix split for supervision. Validation never fits statistics."""
    from evidence import TrainingSplit
    import signals
    x, y = data
    ids = np.arange(cut)
    assess = ids[::5]
    fit = np.setdiff1d(ids, assess)
    if forward:
        fit, assess = ids, np.arange(cut,cut+120)
        cut += 120
    m = build_parent(data, fit, cfg, paths)
    trial = TrainingSplit(x=x[fit], y=y[fit], sha256=digest(x[fit].tobytes()))
    val = dict(x=x[assess], y=y[assess], projected=False)
    costs = {HOLD:score(y[cut:cut+width], m.predict(x[cut:cut+width, :8]))}
    before = signals.measure(m, val)
    for k, s in signals.PLANS["B"].items():
        n = signals.fit(m, trial, s)
        new = signals.measure(n, val)
        eligible = new["rmse"] < before["rmse"] and signals.guard(before, new)
        costs[k] = score(y[cut:cut+width], n.predict(x[cut:cut+width])) if eligible else costs[HOLD]
    if forward or split == "dev":
        # Only contiguous forward splits supervise the cold choice. The internal
        # same-trajectory interpolation control is a separate dev diagnostic.
        store_row(split, dict(signal="init", val=round(before["rmse"],2),
                              choices=dict(signals.PLANS["B"], A8=None)),
                  costs, trial["sha256"], [cut,width,"forward" if forward else "same"])
    return m, trial, val


def simulate(model, data, blocks, test, base_val, action, split, reference=False, collect=False):
    """Compare accepted and rejected forecasts on precisely the same future rows."""
    import bearing_v31 as b
    import drift, signals
    from evidence import TrainingSplit
    import copy
    model = copy.deepcopy(model)
    x, y = data
    if reference:
        # v30 uses the identical spectral anchor with the legacy projection and update bank.
        model.meta["signal_v5"].pop("bearing")
    z = drift.project(model, x)
    source = drift.project(model, base_val["x"])
    val_x, val_y = source, base_val["y"]
    groups = np.zeros(len(val_y), dtype=np.int16)
    train_ids, cohort = np.array([],dtype=int), np.array([],dtype=np.int16)
    stages, adopted, reviews, next_best, raw_best, gains = [], [], [], [], [], []
    for j, (block, valid) in enumerate(zip(blocks, test)):
        pred = drift.corrected(model.meta, z[block])
        stages.append(score(y[block], pred))
        if j == len(blocks)-1:
            break
        fit = np.setdiff1d(block, valid)
        train_ids = np.r_[train_ids, fit]
        cohort = np.r_[cohort, np.full(len(fit),j+1,dtype=np.int16)]
        train = TrainingSplit(x=z[train_ids], y=y[train_ids], cohort=cohort, new=cohort==j+1,
                              projected=True, sha256=digest(train_ids.tobytes()))
        val_x = np.vstack((val_x, z[valid]))
        val_y = np.r_[val_y, y[valid]]
        groups = np.r_[groups,np.full(len(valid), j+1, dtype=np.int16)]
        val = dict(x=val_x, y=val_y, cohort=groups, new=groups==j+1, projected=True)
        before = drift.measure(model,val)
        options = drift.updates("B",model.meta["signal_v5"],len(fit))
        # An optional policy is used only by the separate live stress test.
        key = action(model, train, options) if callable(action) else action
        branch = {HOLD:model}
        review, measurements = {}, {}
        for k,spec in options.items():
            if not collect and key!=k:
                continue
            c = signals.fit(model,train,spec)
            v,r = drift.select_update("B",model,c,train,before,val)
            review[k],measurements[k],branch[k] = r,v,c
        effective = {k:(c if k == HOLD or review[k]["passed"] else model) for k,c in branch.items()}
        if collect:
            # Future targets below are inaccessible to the actual gate and candidate fitting.
            state = digest(json.dumps(model.meta["signal_v5"],sort_keys=True).encode())
            def future(m):
                return score(y[blocks[j+1]], drift.corrected(m.meta,z[blocks[j+1]]))
            def risk(m):
                # Score immediate prediction, remaining frozen trajectory and previously
                # withheld examples. Early and latest holdouts have separate budgets.
                nxt = future(m)
                horizon = np.concatenate(blocks[j+1:])
                rest = score(y[horizon],drift.corrected(m.meta,z[horizon]))
                held = np.concatenate(test[:j+1])
                history = score(y[held],drift.corrected(m.meta,z[held]))
                return float(np.sqrt(.60*nxt*nxt+.10*rest*rest+.30*history*history))
            actual = {k:future(c) for k,c in effective.items()}
            raw = {k:future(c) for k,c in branch.items()}
            risks = {k:risk(c) for k,c in effective.items()}
            next_best.append(min(actual.values()))
            raw_best.append(min(raw.values()))
            gains.append(actual[HOLD])
            ctx = [int(blocks[0][0]),len(block),j,len(fit)]
            TRACES.append(dict(parent=state, split=split, origin=ctx, train=train["sha256"],
                               raw=raw, next=actual, risk=risks, reasons={k:r["reason"] for k,r in review.items()}))
            obs = dict(signal="update",new=len(fit),choices=dict(options,A8=None),**b.evidence(model,train))
            store_row(split,obs,risks,state,ctx)
            for k,r in review.items():
                if r["passed"]:
                    continue
                opt = {a:v for a,v in obs["choices"].items() if a!=k}
                sub = dict(obs,failed=[k],rejected_delta=drift.retry_delta(before,measurements[k]),choices=opt)
                store_row(split,sub,{a:v for a,v in risks.items() if a!=k},state,ctx)
        chosen = effective[key]
        if chosen is not model:
            adopted.append(j+1)
        reviews.append("hold" if key == HOLD else review[key]["reason"])
        model = chosen
    p = drift.corrected(model.meta,z[np.concatenate(blocks)])
    future = np.concatenate(blocks)
    hist = np.concatenate(test[:-1])
    return dict(stages=stages, pooled=float(np.sqrt(np.mean(np.square(stages)))),
                final=score(y[future],p), historical=score(y[hist],drift.corrected(model.meta,z[hist])),
                worst=max(stages),adopted=adopted,reasons=reviews,
                post_oracle=next_best,raw_oracle=raw_best,parent=gains)


def summary(traces):
    d = {}
    for k in traces[0]["results"]:
        rows = [t["results"][k] for t in traces]
        info = {a:np.mean([r[a] for r in rows],axis=0).tolist()
                for a in ("stages","pooled","final","historical","worst")}
        info["acceptance"] = dict(Counter(i for r in rows for i in r["reasons"]))
        if rows[0]["parent"]:
            info.update({a:np.mean([r[a] for r in rows],axis=0).tolist()
                         for a in ("parent","raw_oracle","post_oracle")})
        d[k] = info
    return d


def main(args):
    import signals
    from evidence import TrainingSplit
    from baselines.data import read_dataset
    path = args.data/"B"
    cfg = json.loads((path/"baselines/configs/B.json").read_text())
    sp = read_dataset(path/"public/train.jsonl","regression",[],extend=True)
    data = x,y = sp["x"],sp["y"]
    traces = []
    store_row("train",dict(signal="hold", choices={HOLD:None}), {HOLD:0.}, "none", [])
    for cut in range(320, 1500, 55):
        start(data,cfg,sp["paths"],cut,78,"train",forward=True)
    # The final 390 observations are excluded from every train target and prefix.
    n=len(y)
    plans = [(n-390,78,"dev")]
    for width in (39,52,65,78,91,104,117,130,156):
        for cut in range(n-390-5*width,185,-5*width):
            plans.append((cut,width,"train"))
    for cut,width,split in plans:
        m,trial,val = start(data,cfg,sp["paths"],cut,width,split)
        anchor = signals.fit(m,trial,signals.PLANS["B"]["A2"])
        blocks = np.arange(cut,cut+width*5).reshape(5,width)
        # B's training split is a single bearing. Simulate a second mounting on
        # the withheld source only. Raw train, upcoming blocks, y and the scored
        # predictions for the new observations are never rescaled. Include a
        # same-mount control as a separate stress test, outside supervision.
        for off in range(6):
            gain = (1.4, .7, 1.4, .7, 1.4, 1.)[off]
            vx = val["x"].copy()
            vx[:, [1,3,4,5,6]] *= gain
            vx[:, 8:] += 2*np.log(gain)
            assess = dict(val, x=vx)
            test = [b[off%5::5] for b in blocks]
            results={}
            for key in ("legacy","A2","A0","A4"):
                results[key] = simulate(anchor,data,blocks,test,assess,
                                        "A2" if key=="legacy" else key,split,key=="legacy",key=="A2" and gain!=1.)
            traces.append(dict(cut=cut,width=width,split=split if gain!=1. else "same_"+split,
                               offset=off%5,source_gain=gain,results=results))
    counts = Counter((r["split"],r["obs"]["signal"],r["label"]) for r in PANEL.values())
    report = dict(archive=args.archive,source=sp["sha256"],seed=cfg["seed"],schedules=len(traces),
                  actions=["A2","A0","A4","A8"],summary={split:summary([t for t in traces if t["split"]==split])
                                                       for split in ("train","dev","same_train","same_dev")},counts={str(k):v for k,v in counts.items()})
    for name,doc in (("oracle", report),("bpanel",list(PANEL.values())),("counterfactual",TRACES),("trajectories",traces)):
        (args.output/(name+".json")).write_text(json.dumps(doc, ensure_ascii=False,allow_nan=False)+"\n")
    print(json.dumps(report["summary"],indent=2))
    print(counts)
    if args.sdk:
        # Independent from the action labels. Measure the SDK schedule with the full
        # public validation file for selection only, never for fitting or supervision.
        val=read_dataset(path/"public/validation.jsonl","regression",[],extend=True)
        cut=n-390
        init=build_parent(data,np.arange(cut),cfg,sp["paths"])
        trial=TrainingSplit(x=x[:cut],y=y[:cut],sha256=digest(x[:cut].tobytes()))
        first=signals.fit(init,trial,signals.PLANS["B"]["A2"])
        blocks=np.arange(cut,n).reshape(5,78)
        res={k:simulate(first,data,blocks,[b[::5] for b in blocks],val,"A2" if k=="legacy" else k,
                        "public",k=="legacy",k=="A2") for k in ("legacy","A2","A0","A4")}
        (args.output/"sdk-fixed.json").write_text(json.dumps(res,allow_nan=False,indent=2)+"\n")
        print(json.dumps(res))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--sdk", action="store_true")
    args=parser.parse_args()
    os.umask(0o077)
    args.output.mkdir(exist_ok=True,parents=True)
    z=ROOT/"dist/lora_ver31.zip"
    args.archive=digest(z.read_bytes())
    with TemporaryDirectory() as tmp:
        with ZipFile(z) as f:
            f.extractall(tmp)
        sys.path.insert(0,str(Path(tmp)/"src"))
        main(args)
