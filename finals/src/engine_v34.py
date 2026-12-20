"""Independent cold-start evidence from operating-corrected component responses.

Fit one ridge head only. Estimate sensitivity to changes in source weights
by differentiating its normal equations, keeping the feature scaling fixed.
"""
import numpy as np

from evidence import TrainingSplit
import health_v29
import life_state

WIDTH = 2
# Sensor family, ridge, shrinkage towards within-machine contrasts, response
# transform, lower phase, cycle cap, gain, source uncertainty scale.
PARAMETERS = {
    "health": ("all", .0031622776601683794, 1., 0., .70, 3., .75, 4.),
    "curve": ("transient", .1, 1., 5., .70, 6., .25, 4.),
    "robust": ("cross", .00031622776601683794, 1., -1., .55, 3., .25, 4.),
}


def _features(h, x, q, phase, name):
    gas = life_state._flight(h, x)-h["mean"]
    if name == "gas":
        return gas
    dyn = x[:, 219:255]
    if name == "transient":
        return dyn[:, :12]
    if name == "dynamic":
        return dyn
    pressure = x[:, 255]-x[:, 18:73]@h["innovation"]["axis"]
    if name == "pressure":
        return np.column_stack((gas, pressure, dyn))
    state = np.column_stack((q, np.arcsinh(q/max(h["noise"], .001)), phase))
    if name == "mode":
        return np.column_stack((state, gas@h["auxiliary"], pressure, gas))
    legs = health_v29._conditions(h, x[:, 85:219])
    if name == "cross":
        return np.column_stack((state, legs, dyn, pressure, gas))
    if name == "all":
        return np.column_stack((gas, legs, pressure, dyn))
    raise ValueError("unknown component set")


def _source(h, train, groups):
    if not isinstance(train, TrainingSplit) or train.get("projected"):
        raise ValueError("initial training flights required")
    x, y = train["x"], train["y"]
    q = (life_state._flight(h, x)-h["mean"])@h["axis"]-h["origin"]
    _, _, phase = life_state._population_rul(h, q, np.zeros_like(q), np.zeros_like(q))
    true = np.zeros_like(y)
    for g in groups:
        true[g] = y[g]/max(1., y[g].max())
    return q, phase, true


def _solve(h, y, groups, a, phase, true, params):
    _, ridge, within, rate = params[:4]
    if rate > 0.:
        target = np.exp(-rate*true)
    elif rate < 0.:
        target = y/h["typical"]-phase
    else:
        target = true-phase
    # Each trajectory contributes equal mass regardless of how long it ran.
    xx = np.array([a[g].mean(0) for g in groups])
    yy = np.array([target[g].mean() for g in groups])
    mu, ctr = xx.mean(0), yy.mean()
    u = np.vstack([a[g]-mu-within*(m-mu) for g, m in zip(groups, xx, strict=True)])
    z = np.concatenate([target[g]-ctr-within*(m-ctr) for g, m in zip(groups, yy, strict=True)])
    weight = np.concatenate([np.full(len(g), 1./(len(g)*len(groups))) for g in groups])
    sd = np.sqrt(weight @ (u*u)).clip(1.e-10)
    u /= sd
    gram = u.T@(u*weight[:, None])+ridge*np.eye(u.shape[1])
    coef = np.linalg.solve(gram, u.T@(weight*z))
    # First-order influence of each source on the shared estimate. These
    # are slope derivatives, not candidate regressors or a label cache.
    gradient = u*(weight*(z-u@coef))[:, None]
    start = np.cumsum([0]+[len(g) for g in groups[:-1]])
    scores = np.add.reduceat(gradient, start, axis=0)
    scores -= scores.mean(0)
    influence = np.linalg.solve(gram, scores.T)
    matrix = np.column_stack((coef, influence))/sd[:, None]
    intercept = np.r_[ctr, (yy-ctr-(xx-mu)@matrix[:, 0])/len(groups)]
    return dict(center=mu.tolist(), weight=matrix.tolist(), offset=intercept.tolist())


def fit(h, train, groups):
    params = PARAMETERS[h["spec"]["engine"]]
    q, phase, true = _source(h, train, groups)
    a = _features(h, train["x"], q, phase, params[0])
    return dict(params=list(params), **_solve(h, train["y"], groups, a, phase, true, params))


def _read(h, p, a, state, rate):
    result = (a-state["center"])@np.asarray(state["weight"])+state["offset"]
    v, influence = result[:, 0], result[:, 1:]
    if rate > 0.:
        v = np.clip(v, np.exp(-rate), 1.)
        move = -np.log(v)/rate-p[:, 4]
        scale = 1./(rate*v)
    else:
        move, scale = v, 1.
    uncertainty = np.linalg.norm(influence, axis=1)*scale*h["typical"]
    return move*h["typical"], uncertainty


def _adjust(p, move, uncertainty, params):
    lower, cap, gain, spread = params[4:]
    age = np.clip((p[:, 4]-lower)/.2, 0., 1.)
    confidence = age/np.hypot(1., uncertainty/spread)
    limit = np.minimum(cap, np.maximum(1., p[:, 3]))
    delta = gain*confidence*np.clip(move, -limit, limit)
    return np.where(p[:, 6:7] > 0., np.column_stack((delta, confidence)), 0.)


def project(h, x, p):
    state = h["engine"]
    params = state["params"]
    a = _features(h, x, p[:, 1], p[:, 4], params[0])
    move, uncertainty = _read(h, p, a, state, params[3])
    return _adjust(p, move, uncertainty, params)


def cold(h, p, base):
    if "engine" not in h or "posterior" in h:
        return base
    return np.where(p[:, 6], np.clip(base+p[:, 18], 0., h["max_rul"]), base)
