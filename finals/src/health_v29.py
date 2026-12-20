"""Climb and descent gas-path expert, calibrated from training flights only."""
import numpy as np

import cold_v28
from evidence import TrainingSplit


def observe(s, design, response):
    """Two directional profiles. Normalize vertical speed within each leg."""
    dz = np.gradient(s[:, 0])
    w = np.stack((np.maximum(dz, 0.), np.maximum(-dz, 0.)))
    mass = w.sum(1, keepdims=True)
    # A level flight can lack one or both legs.
    w = np.divide(w, mass, out=np.full_like(w, 1./len(s)), where=mass > 0.)
    return np.column_stack((w @ design, w @ response)).ravel()


def _conditions(h, x):
    fields = np.asarray(x).reshape(len(x), 2, 67)
    z = fields[:, :, 55:]-fields[:, :, :55] @ np.asarray(h["condition"])-h["mean"]
    return z.reshape(len(x), 24)


def fit(h, train, groups):
    """Use a dimensionless exponential wear proxy to separate lifetime and age."""
    if not isinstance(train, TrainingSplit) or train.get("projected"):
        raise ValueError("initial training flights required")
    x, y = train["x"][:, 85:-1], train["y"]
    take = np.concatenate(groups)
    z = _conditions(h, x[take])
    mu, sd = z.mean(0), np.maximum(z.std(0), 1.e-10)
    a = (z-mu)/sd
    target = np.concatenate([np.exp(-5.*y[g]/max(y[g].max(), 1.)) for g in groups])
    center = float(target.mean())
    coef = np.linalg.solve(a.T @ a+.1*len(a)*np.eye(a.shape[1]), a.T @ (target-center))
    # Calibrate disagreement between the full flight and the two legs.
    whole = train["x"][take, 73:85]-train["x"][take, 18:73] @ h["condition"]-h["mean"]
    gap = (z.reshape(len(z), 2, 12).mean(1)-whole) @ h["axis"]
    return dict(mu=mu.tolist(), sd=sd.tolist(), center=center, coef=coef.tolist(),
                offset=float(np.median(gap)), width=float(max(gap.std(), .25*h["noise"], 1.e-6)))


def project(h, x):
    state = h["health"]
    z = _conditions(h, x)
    wear = ((z-state["mu"])/state["sd"]) @ state["coef"]+state["center"]
    phase = -np.log(np.clip(wear, np.exp(-5.), 1.))/5.
    legs = z.reshape(len(z), 2, 12).mean(1) @ h["axis"]-h["origin"]-state["offset"]
    return np.column_stack((phase, legs))


def _unit(x):
    return np.clip(x, 0., 1.)


def readout(h, p):
    """Fuse a directional phase estimate and a cross-view wear estimate."""
    sensor = h["spec"].get("sensor")
    if sensor == "pulse":
        p = p.copy()
        p[:, 10] = p[:, 13]
    ref = cold_v28.components(h, p)[0]
    noise = max(h["noise"], .001)
    q, sd, phase = p[:, 1]/noise, p[:, 3], p[:, 4]
    heat, novelty, slow = p[:, 7], p[:, 8], _unit(p[:, 9])
    # Long-life support is useful when wear is weak. A short-life
    # vote instead shrinks an uncertain age toward the lower end of
    # the healthy quartile, with headroom for phase disagreement.
    # A resolved hot regime is informative only while the inverse is noisy.
    young = slow*_unit((2. if sensor else 1.)-q)
    thermal = _unit((heat-4.)/4.)*_unit((q-3.)/3.)*_unit((8.-q)/2.)
    sensitivity = {"pulse": .6, "range": .3}.get(sensor, 0.)
    weight = np.maximum((.6 if sensor else .5)*young, sensitivity*thermal*_unit(-p[:, 9]))
    delta = np.clip((p[:, 11]-phase)*h["typical"], -sd, sd)
    pulse = weight*np.clip(delta, -.5*sd, .5*sd)
    fast = _unit(-p[:, 9])*_unit((phase-.65)/.1)*_unit(q-2.)
    pivot = (.75-phase)*h["typical"]+.25*(delta-sd*_unit((heat-5.)/5.))
    pulse += .5*fast*np.clip(pivot, -sd, sd)
    # If leg-specific wear is significantly higher than the whole-flight
    # reading, compare the gap to the training distribution.
    # Discount the phase channel where its inputs support an older engine.
    divergence = (p[:, 12]-p[:, 1])/h["health"]["width"]
    support = _unit((divergence-1.)/2.)*_unit(3.-q)*_unit((phase-.65)/.2)
    if sensor == "range":
        support = np.maximum(support, novelty*_unit(-q)*_unit(divergence+.5))
    cap = np.minimum(sd, h["cold_band"]["window"])
    cut = .5*support*(.5+.5*novelty)*cap
    out = np.clip(ref+(1.-support)*pulse-cut, 0., h["max_rul"])
    return np.where(p[:, 6], out, p[:, 5]), ref, pulse, cut


def bridge(h, p, base):
    """Short-range forecast only when a permanent clock is unresolved."""
    low, span, q0, width, reg, sd, heat, hv, _ = h["limit"]
    q = p[:, 1]/max(h["noise"], .001)
    step = (q-q0)/max(width, 1.)
    a = (p[:, 2]-reg)/max(2.*sd, 1.5)
    b = (p[:, 7]-heat)/max(2.*hv, 2.)
    match = np.exp(-.25*(a*a+b*b))*_unit(1.+.5*step)*_unit(3.-.5*step)
    # Shrink toward one observed span past the lower end. A broad label
    # window or clearly different sensor regime favors the guarded readout.
    trust = match/(1.+(2.*span/max(h["cold_band"]["window"], 1.))**4)
    move = np.clip(low-span-base, -p[:, 3], p[:, 3])
    return np.where(p[:, 6], np.clip(base+h["bridge"]*trust*move, 0., h["max_rul"]), p[:, 5])


def audit(h, train):
    """Compute paired errors only after new labels enter the training stream."""
    if not isinstance(train, TrainingSplit):
        raise ValueError("training split required")
    if not train.get("projected") or "posterior" in h or "health" not in h:
        return None
    mask = train["new"] & (train["x"][:, 6] > 0.)
    if not mask.any():
        return None
    p, y = train["x"][mask], train["y"][mask]
    pred, ref, pulse, cut = readout(h, p)
    d = pred-ref
    return dict(pair=[28, 29], n=len(y), active=int((abs(d) > 1.e-7).sum()),
                lower=int((d < -1.e-7).sum()), higher=int((d > 1.e-7).sum()),
                phase=int((abs(pulse) > 1.e-7).sum()), wear=int((cut > 1.e-7).sum()),
                mean_change=float(d.mean()), max_cut=float(max(0., -d.min())),
                bias=[float(np.mean(z-y)) for z in (ref, pred)],
                rmse=[float(np.sqrt(np.mean((z-y)**2))) for z in (ref, pred)])
