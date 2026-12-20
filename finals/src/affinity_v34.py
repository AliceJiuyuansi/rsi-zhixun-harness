"""Posterior over training-engine families conditional on three off-axis modes."""
import numpy as np

from evidence import TrainingSplit


def fit(h, train, groups):
    import life_state
    if not isinstance(train, TrainingSplit) or train.get("projected"):
        raise ValueError("only unprojected training flights identify the source modes")
    gas = life_state._flight(h, train["x"])-h["mean"]
    x = gas@h["auxiliary"]
    # Match the healthy subspace, not the absolute degradation magnitude.
    healthy = [x[g[:max(3, len(g)//3)]] for g in groups]
    centers = np.array([np.median(block, axis=0) for block in healthy])
    within = np.mean([np.cov(block.T) for block in healthy], axis=0)
    precision = np.linalg.inv(.65*within+.35*np.diag(within.diagonal())+.03*np.eye(3))
    span = np.array([np.ptp(train["y"][g]) for g in groups])
    scale = (span-span.mean())/max(1., span.std())
    return dict(centers=centers.tolist(), precision=precision.tolist(),
                contrast=np.tanh(scale).tolist(), branch=h["spec"]["engine"])


def membership(a, modes):
    dx = modes[:, None, :]-np.asarray(a["centers"])
    dist = ((dx@a["precision"])*dx).sum(axis=2)
    # Heavy tails avoid a confident extrapolation in an unfamiliar environment.
    logits = -2.5*np.log1p(dist/5.)
    prob = np.exp(logits-logits.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    affinity = prob@a["contrast"]
    support = np.sqrt(1./(1.+dist.min(1)/9.))
    return affinity, support


GAINS = {"health": .12, "curve": .35, "robust": .35}


def adjust(a, modes, vote, phase):
    affinity, support = membership(a, modes)
    strength = GAINS[a["branch"]]*(1.-vote**2)**2*np.clip((phase-.55)/.2, 0., 1.)
    return vote+strength*(support*affinity-vote)
