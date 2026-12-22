"""Summarize immutable paired C windows. Oracles have access to future scores
only for diagnostics. Baseline row flags alone determine group membership.
"""
from argparse import ArgumentParser
from pathlib import Path
import json

import numpy as np


def report(baseline, candidate):
    a, b = (json.loads(f.read_bytes()) for f in (baseline,candidate))
    assert len(a)==len(b) and all((x["key"],x["pos"])==(y["key"],y["pos"]) for x,y in zip(a,b,strict=True))
    fields = lambda k: np.array([r[k] for r in a])
    key = fields("key")
    pos = fields("pos")
    assert np.array_equal(pos == 4,fields("aligned"))
    prior = np.asarray([r["error"] for r in a])
    after = np.asarray([r["error"] for r in b])
    np.testing.assert_allclose(prior[:,2], after[:,2], atol=1.e-9, rtol=0.)
    losses = np.mean(prior[:,:,:5]**2,axis=2)
    test = np.mean(after[:,0,:5]**2,axis=1)
    fresh = prior[:,:,-1]**2
    rmse = lambda m: round(float(np.sqrt(np.mean(m))),6)
    gain = fields("gain")
    population = fields("interval") & fields("active") & ~fields("overlay")
    weak = population & (fields("weak") > .5)
    novel = weak & (fields("novel") > .5)
    sub = novel & fields("short")
    z = prior[:,0,:5]-prior[:,1,:5]
    weights = np.clip(-np.sum(z*prior[:,1,:5],axis=1)/np.maximum(np.sum(z*z,axis=1),1.e-18),0.,1.)
    optimum = prior[:,1,:5]+weights[:,None]*z
    def group(mask):
        n = int(mask.sum())
        if not n:
            return dict(n=n)
        old, durable, cold = losses[mask].T
        new = test[mask]
        mean_better = old < durable - 1.e-8
        mean_worse = old > durable + 1.e-8
        v_better = fresh[mask,0] < fresh[mask,1]-1.e-8
        v_worse = fresh[mask,0] > fresh[mask,1]+1.e-8
        return dict(n=n, old=rmse(old), durable=rmse(durable), cold=rmse(cold),
                    binary_oracle=rmse(np.minimum(old,durable)),
                    blend_oracle=rmse(optimum[mask]**2),
                    three_way_oracle=rmse(np.minimum(np.minimum(old,durable),cold)),
                    single_check=rmse(np.where(v_worse,durable,old)),
                    check_better=int(v_better.sum()), check_worse=int(v_worse.sum()),
                    wrong_hold=int((v_worse & mean_better).sum()), wrong_enable=int((v_better & mean_worse).sum()),
                    old_bias=round(float(prior[mask,0,:5].mean()),6), new_bias=round(float(after[mask,0,:5].mean()),6),
                    old_worst=rmse(old.max()), new_worst=rmse(new.max()),
                    old_tail=rmse(np.sort(old)[-max(1,int(np.ceil(.1*n))):]),
                    new_tail=rmse(np.sort(new)[-max(1,int(np.ceil(.1*n))):]),
                    new=rmse(new), wins=int((new < old-1.e-8).sum()), losses=int((new > old+1.e-8).sum()))
    masks = dict(all=np.ones(len(a),bool), unchanged_source=(key[:,1]==0), original=(key[:,1]==0)&(key[:,2]==0),
                 active_interval=population, weak=weak, weak_novel=novel, weak_novel_short=sub,
                 weak_novel_long=novel&~sub, deferred=~population,
                 active_validation_out_of_support=population & ~fields("aligned"),
                 active_validation_forward=population & fields("aligned"),
                 weak_full_strength=weak & (gain == 1.))
    for i in range(5):
        masks["active_pos_"+str(i)] = population & (pos==i)
    for i in range(4):
        masks["device_"+str(i)] = key[:,0]==i
        masks["active_device_"+str(i)] = population & (key[:,0]==i)
    return {k:group(m) for k,m in masks.items()}


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("baseline",type=Path)
    cli.add_argument("candidate",type=Path)
    print(json.dumps(report(**vars(cli.parse_args())),indent=2,allow_nan=False))
