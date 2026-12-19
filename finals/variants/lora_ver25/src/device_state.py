"""Type the gas path before choosing a cold prior or a streaming device clock."""
from copy import deepcopy
from hashlib import sha256
import json

import numpy as np

from evidence import TrainingSplit
import device_prior
import life_state as core
from life_state import sections, UPDATE
import thermal

INITIAL = {"A7": {"family": "typed", "risk": "adaptive"},
           "A5": {"family": "typed", "risk": "pooled"}}
WIDTH = 10


def fit(parent, train, spec):
    if not isinstance(train, TrainingSplit):
        raise ValueError("verified training split required")
    x, y = train["x"], train["y"]
    if not train.get("projected"):
        if spec not in INITIAL.values():
            raise ValueError("unknown fleet policy")
        child = core.fit(parent, train, core.INITIAL["A7"])
        h = child.meta["signal_v5"]
        z = core._flight(h, x)-h["mean"]
        groups = [g for g in sections(y) if len(g) >= 12 and np.ptp(y[g]) > 0.]
        h.update(transfer=25, spec=spec, thermal=thermal.fit_type(h, z))
        h.update(device_prior.fit(h, z, groups))
        # Complete the last binned knot at the measured end of each lifetime.
        wear = z @ h["axis"]-h["origin"]
        for (knots, labels), group in zip(h["curves"], groups, strict=True):
            last = group[np.argmin(y[group])]
            if wear[last] > knots[-1]:
                knots.append(float(wear[last]))
                labels.append(float(y[last]))
        h.pop("anchor")
        h["anchor"] = sha256(json.dumps(h, sort_keys=True, allow_nan=False).encode()).hexdigest()
        h["consumed"] = [key.hex() for key in train.get("keys", ())]
        return child
    if spec not in UPDATE.values() or parent.meta["signal_v5"]["train"] == train["sha256"]:
        raise ValueError("unknown policy or duplicate release")
    m = train["new"] & (x[:, 6] > 0.)
    if not m.any():
        raise ValueError("no new gas observations")
    child = deepcopy(parent)
    h = child.meta["signal_v5"]
    h.update(thermal.updates(h, x[m], y[m], spec["method"]))
    h["consumed"].extend(k.hex() for k, used in zip(train.get("keys", ()), m) if used)
    h["train"] = train["sha256"]
    return child


def project(model, x):
    h = model.meta["signal_v5"]
    p = core.project(model, x)
    z = core._flight(h, x)-h["mean"]
    q = p[:, 1]
    cold, novelty, vote = device_prior.predict(h, q, z @ h["auxiliary"], p[:, 0], p[:, 4])
    if h["spec"]["risk"] == "pooled":
        cold += .5*(1.-novelty)*(p[:, 0]-cold)
    p[:, 0] = np.where(p[:, 6], cold, p[:, 5])
    return np.column_stack((p, thermal.score(h, z, q), novelty, vote))


def predict(h, p):
    if p.ndim != 2 or p.shape[1] != WIDTH or not np.isfinite(p).all():
        raise ValueError("invalid device projection")
    return thermal.predict(h, p)


def transfer(h, x, y, method):
    # Test extrapolation to lower RUL inside a release. A singleton
    # contributes no evidence for changing the prior.
    order = np.argsort(-y, kind="stable")
    if len(y) < 2:
        return [0., 0.]
    fit, held = np.array_split(order, 2)
    probe = dict(h, **thermal.updates(h, x[fit], y[fit], method))
    return [float(np.sqrt(np.mean((predict(model, x[held])-y[held])**2))) for model in (h, probe)]


def review(parent, child, train, before, val):
    import drift
    m = train["new"] & (train["x"][:, 6] > 0.)
    x, y = train["x"][m], train["y"][m]
    h, c = (v.meta["signal_v5"] for v in (parent, child))
    old, new = transfer(h, x, y, c["method"])
    after = drift.measure(child, val)
    safe = all(k not in before or after[k] <= factor*before[k]+1.e-8
               for k, factor in (("rmse", 1.20), ("historic_rmse", 1.20), ("worst_loss", 1.40)))
    fresh = after.get("fresh_rmse", after["rmse"])
    prior = before.get("fresh_rmse", before["rmse"])
    # Error propagation through inverse exponential wear in units of cycles.
    noise = max(h["noise"], .001)
    rate = np.median(np.asarray(h["profiles"])[:, 2])
    resolution = noise/(max(x[:, 1].mean(), noise)*rate)
    identifiable = x[:, 1].mean() > 6.*noise or np.ptp(x[:, 1]) > 4.*noise
    supported = identifiable and new <= old+1.5*resolution
    forward = new < old and fresh <= max(before["rmse"], prior)
    recovery = fresh < prior and new < min(old+1., 1.25*old)
    ok = bool(len(y) >= 2 and safe and (supported or forward or recovery))
    if len(h["profiles"]) < 3:
        # Without a majority group the historical fleet is a weak reference.
        # Retain global bounds and allow an absolute margin for sampling noise.
        margin = .25*h["scatter"]
        safe = (after["rmse"] <= 1.20*before["rmse"]+margin
                and after["worst_loss"] <= 1.40*before["worst_loss"]+margin)
        ok = bool(len(y) >= 2 and safe and (new <= old+1.5*resolution or fresh < prior+resolution))
    return after, dict(passed=ok, validation=bool(safe), forward_rmse=[old, new],
                       resolved=bool(identifiable), cycle_noise=float(resolution),
                       clock=c["clock"], seen=c["seen"], method=c["method"],
                       reason="pass" if ok else "validation" if not safe else "transfer",
                       risk=None if ok else "transfer")


def evidence(parent, train):
    if not isinstance(train, TrainingSplit):
        raise ValueError("training data required")
    if not train.get("projected"):
        return core.evidence(parent, train)
    h = parent.meta["signal_v5"]
    mask = train["new"] & (train["x"][:, 6] > 0.)
    x, y = train["x"][mask], train["y"][mask]
    if not len(y):
        return [0]
    e = y-predict(h, x)
    snr = x[:, 1]/max(h["noise"], .001)
    return [len(y), h.get("seen", 0), float(np.median(e)), float(np.ptp(y)),
            float(np.mean(x[:, 8])), float(np.mean(x[:, 9])), float(snr.mean()), float(np.ptp(snr))]
