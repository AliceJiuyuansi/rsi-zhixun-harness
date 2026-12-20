"""Separate operating-condition error from early-life wear for one flight.

The local smoother sees only source trajectories at fit time. The checkpoint
contains a reduced radial model of the operating error, not the trajectories.
Neither the population wear axis nor the subsequent device clock is changed.
"""
import numpy as np

from evidence import TrainingSplit
import life_state


def _centers(x):
    # Split the highest-scatter cell on its principal direction. Every
    # center averages at least two training observations, including when
    # a source is sparse. Index order is irrelevant for inference.
    cells = [x]
    while len(cells) < 48:
        energy = [np.sum(group.var(0))*len(group) if len(group) >= 4 else 0.
                  for group in cells]
        index = int(np.argmax(energy))
        if energy[index] <= 1.e-12:
            break
        group = cells.pop(index)
        delta = group-group.mean(0)
        axis = np.linalg.eigh(delta.T@delta)[1][:, -1]
        order = np.argsort(delta@axis, kind="stable")
        cells.extend(np.array_split(group[order], 2))
    return np.array([group.mean(0) for group in cells])


def _kernel(x, centers):
    distance = (np.sum(x*x, axis=1)[:, None] + np.sum(centers*centers, axis=1)
                - 2.*x@centers.T)
    return np.exp((-1.5/x.shape[1])*np.maximum(0., distance))


def fit(h, train, groups):
    if not isinstance(train, TrainingSplit) or train.get("projected"):
        raise ValueError("initial training trajectories required")
    x, y = train["x"], train["y"]
    q = (life_state._flight(h, x)-h["mean"])@h["axis"]-h["origin"]
    # Exclude the terminal, strongly accelerating part of each trajectory.
    # The Gaussian smoother uses actual cycle separations even for missing
    # flights. Only the high-frequency residual trains the condition model.
    healthy = [g[y[g] > .40*y[g].max()] for g in groups]
    errors = []
    for g in healthy:
        distances = (y[g, None]-y[g])/6.
        weight = np.exp(-.5*distances**2)
        errors.append(q[g]-(weight@q[g])/weight.sum(1))
    design = x[np.concatenate(healthy), 18:38]
    mean = design.mean(0)
    sd = design.std(0).clip(1.e-12)
    z = (design-mean)/sd
    centers = _centers(z)
    matrix = _kernel(z, centers)
    penalty = _kernel(centers, centers)+1.e-5*np.eye(len(centers))
    coef = np.linalg.solve(matrix.T@matrix+penalty, matrix.T@np.concatenate(errors))
    return dict(mean=mean.tolist(), sd=sd.tolist(), centers=centers.tolist(), coef=coef.tolist())


def project(h, x, p):
    model = h["scale"]
    z = (x[:, 18:38]-model["mean"])/model["sd"]
    # Unsupported regimes have negligible kernel mass and fall back to
    # the original scale. This immutable column survives projection reuse.
    return _kernel(z, np.asarray(model["centers"]))@model["coef"]


def cold(h, p, base):
    if "scale" not in h or "posterior" in h:
        return base
    # A positive operating error makes a healthy engine appear older.
    # Scale the inverse by disagreement with the launch estimate, taper
    # once wear is resolved and bound the change in remaining cycles.
    support = np.clip((p[:, 4]-.55)/.20, 0., 1.)
    sensitivity = 300.*(1.+.75*np.tanh(base-p[:, 13]))
    change = np.clip(support*sensitivity*p[:, 18], -4., 4.)
    # Orthogonal regime distance is already calibrated on healthy source
    # flights. Unknown regimes get exactly the lifetime estimate.
    adjusted = np.clip(base+change, 0., h["max_rul"])
    return np.where(p[:, 6], base+(1.-p[:, 8]**2)*(adjusted-base), base)
