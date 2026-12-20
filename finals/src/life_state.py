"""C. Invert a noisy exponential degradation process with a device-specific clock.

The operating-condition transform and population distribution are frozen after
the first fit. Later releases update sufficient statistics, never the features.
"""
from copy import deepcopy
from hashlib import sha256
import json

import numpy as np
from evidence import TrainingSplit

WIDTH = 7
INITIAL = {"A5": {"family": "state", "risk": "cautious"},
           "A7": {"family": "state", "risk": "neutral"}}
UPDATE = {"A7": {"method": "joint"}, "A0": {"method": "offset"}}


def sections(y):
    return np.split(np.arange(len(y)), np.flatnonzero(np.diff(y) > 0.)+1)


def _flight(h, x):
    if x.ndim != 2 or x.shape[1] not in (86, 220, 256, 257) or not np.isfinite(x).all():
        raise ValueError("expected v4 flight moments")
    return x[:, 73:85]-x[:, 18:73] @ h["condition"]


def _curve(q, y):
    # Profile the likelihood over the exponential rate, solving the
    # healthy offset and amplitude at each rate by least squares.
    life = np.ptp(y)
    rates = np.linspace(1., 8., 141)/life
    t = np.exp(-y[:, None]*rates)
    dz = t-t.mean(0)
    b = (dz.T @ (q-q.mean()))/np.maximum((dz*dz).sum(0), 1.e-12)
    a = q.mean()-b*t.mean(0)
    rms = np.sqrt(((q[:, None]-a-b*t)**2).mean(0))
    j = int(np.argmin(rms))
    return [a[j], b[j], rates[j], rms[j], life]


def population(z, y, groups):
    # Whiten by within-device acceleration noise. Search for the most
    # reproducible slow direction, independent of flight ordering at query.
    noise = np.vstack([np.diff(z[g], n=2, axis=0) for g in groups])
    cov = (noise.T @ noise)/(6.*len(noise))
    root = np.linalg.cholesky(cov+1.e-11*np.eye(len(cov))+1.e-5*np.diag(cov.diagonal().clip(1.e-10)))
    transform = np.linalg.solve(root, np.eye(len(root))).T
    _, _, vt = np.linalg.svd(z @ transform, full_matrices=False)
    axis = transform @ vt[0]
    q = z @ axis
    axis *= np.sign(np.mean([q[u[-1]]-q[u[0]] for u in groups]))
    raw = np.array([_curve(z[g] @ axis, y[g]) for g in groups])
    base, amp = raw[:, :2].mean(0)
    if amp <= 1.e-8 or min(raw[:, 1]) <= 0.:
        raise ValueError("no identifiable wear axis")
    q = (z @ axis-base)/amp
    params = np.array([_curve(q[g], y[g]) for g in groups])
    # Orthogonal axes describe operating regimes without reusing the
    # dominant wear component in the similarity test.
    aux = transform @ vt[1:4].T
    aux /= np.maximum((z @ aux).std(0), 1.e-8)
    norm = np.linalg.norm(z @ aux, axis=1)
    curves = []
    for g in groups:
        blocks = np.array_split(g, min(16, len(g)//2))
        knots = np.maximum.accumulate([np.median(q[u]) for u in blocks])
        curves.append([knots.tolist(), [float(y[u].mean()) for u in blocks]])
    return dict(axis=(axis/amp).tolist(), origin=float(base/amp), auxiliary=aux.tolist(),
                radius=float(max(1.e-6, np.quantile(norm, .9))), curves=curves,
                profiles=params.tolist(), typical=float(np.mean(params[:, 4])),
                scatter=float(np.std(params[:, 4], ddof=1)), noise=float(np.median(params[:, 3])),
                kappa=float(np.median(params[:, 2]*params[:, 4])),
                resolution=float(np.std(np.concatenate([np.diff(q[g], n=2) for g in groups]))/np.sqrt(6.)))


def initial(parent, train, spec):
    if not isinstance(train, TrainingSplit) or train.get("projected") or spec not in INITIAL.values():
        raise ValueError("unprojected training split and state policy required")
    child = deepcopy(parent)
    y, x, stats = train["y"], train["x"], train["condition"]
    groups = [g for g in sections(y) if len(g) >= 12 and np.ptp(y[g]) > 0.]
    if len(groups) < 2:
        raise ValueError("need two complete training trajectories")
    h = dict(transfer=24, train=train["sha256"], spec=spec, max_rul=float(y.max()))
    if not x[:, -1].all():
        raise ValueError("incomplete initial fleet")
    var = stats["xx"].diagonal()/(len(x)*512.)+x[:, 18:73].var(0)
    h["condition"] = np.linalg.solve(stats["xx"]+1.e-6*512*len(x)*np.diag(var.clip(1.e-12)),
                                     stats["xy"]).tolist()
    raw = _flight(h, x)
    h.update(mean=raw.mean(0).tolist())
    z = raw-h["mean"]
    h.update(population(z, y, groups))
    h["max_rul"] = max(h["max_rul"], h["typical"]+2.*h["scatter"])
    h["anchor"] = sha256(json.dumps(h, sort_keys=True, allow_nan=False).encode()).hexdigest()
    child.meta["signal_v5"] = h
    return child


def _population_rul(h, q, distance, starter):
    # Before any target labels, marginalize the sensor error against
    # monotone measurements from the training trajectories. Normalize by
    # each engine's lifespan before integrating the population prior.
    offsets = np.linspace(-4., 4., 17)
    query = q[:, None]+offsets*h["resolution"]
    profiles = np.asarray(h["profiles"])
    span = profiles[:, 4]
    values = np.stack([np.interp(query, *line) for line in h["curves"]], axis=-1)
    phase = values/span
    mean = phase.mean(2)
    spread = max(1., h["scatter"])
    asym = (values.mean(2)-np.median(values, axis=2))/spread
    contrast = np.maximum(np.ptp(phase, axis=2)-.125, 0.)
    shape = np.tanh(6.*(asym+contrast))
    start = min(line[0][0] for line in h["curves"])
    shape *= np.clip(1.+(query-start)/max(1.e-6, 2.*h["resolution"]), 0., 1.)
    extra = 1.+.5*np.clip((mean-.75)*4., 0., 1.)*np.maximum(shape, 0.)
    fraction = mean+.5*np.maximum(shape, 0.)*(phase.max(2)-mean)
    distance = np.clip(1.5*distance-1.75, 0., 1.)[:, None]
    short = h["typical"]-1.5*spread
    estimate = (1.-distance)*fraction*(h["typical"]+spread*shape*extra)+distance*mean*short
    natural = values.mean(2)
    phase_weight = np.clip((mean-.12)/.30, 0., 1.)
    marginal = natural+phase_weight*(estimate-natural)
    w = np.exp(-.125*offsets**2)
    w /= w.sum()
    center = marginal @ w
    sd = np.sqrt(np.maximum(0., (values.var(2)+(marginal-center[:, None])**2) @ w))
    if h["spec"]["risk"] == "cautious":
        # Protect against extrapolation when the orthogonal sensors are
        # unfamiliar and the candidate clocks differ significantly.
        uncertainty = np.clip(sd/spread, 0., 1.)
        center += distance[:, 0]*uncertainty*np.minimum(starter-center, 0.)
    return center.clip(0., h["max_rul"]), sd, mean @ w


def project(model, x):
    h = model.meta["signal_v5"]
    raw = _flight(h, x)
    z = raw-h["mean"]
    q = z @ h["axis"]-h["origin"]
    modes = z @ h["auxiliary"]
    distance = np.linalg.norm(modes, axis=1)/h["radius"]
    _, logits = model.forward(model.normalized(x[:, :18]))
    starter = np.maximum(0., logits[:, 0]*model.meta["target_scale"]+model.meta["target_mean"])
    cold, sd, frac = _population_rul(h, q, distance, starter)
    valid = x[:, -1] > 0.
    return np.column_stack((np.where(valid, cold, starter), q, modes[:, 0], sd, frac, starter, valid))


def _posterior(h, x, y, method):
    # q = a + b exp(-rate * RUL). The device has one unknown offset,
    # amplitude and rate. Profile-integrate the first two using Gaussian
    # priors. Each release adds normal equations, never copies raw rows.
    pop = np.asarray(h["profiles"])
    sigma = max(.001, h["noise"])
    prior = pop[:, :2].mean(0)
    scale = np.maximum(pop[:, :2].std(0, ddof=1), [2.*sigma, 4.*sigma])
    rates = np.asarray(h["rates"])
    q = x[:, 1]
    sig = x[:, 2]
    t = np.exp(-rates[:, None]*y)
    raw = np.column_stack((np.full(len(t), len(y)), t.sum(1), (t*t).sum(1),
                           np.full(len(t), q.sum()), t @ q, np.full(len(t), q @ q)))
    stats = np.asarray(h.get("moments", 0.))+raw
    n, sx, ss, sy, xy, yy = stats.T
    pa, pb = (sigma/scale)**2
    A, B, C = n+pa, sx, ss+pb
    u, v = sy+pa*prior[0], xy+pb*prior[1]
    det = A*C-B*B
    a = (C*u-B*v)/det
    b = (A*v-B*u)/det
    cost = (yy+pa*prior[0]**2+pb*prior[1]**2-a*u-b*v)/sigma**2
    r0 = np.median(pop[:, 2])
    r_sd = max(np.std(pop[:, 2]), .1*r0)
    ll = -.5*((rates-r0)/r_sd)**2-.5*np.log(det)-.5*cost
    if method == "offset":
        ll = -.5*((rates-r0)/(.025*r0))**2
    elif method != "joint":
        raise ValueError("unknown adaptation")
    # A device must have at least as much life as any observed target.
    lower = max(h.get("lower", 0.), float(np.max(y)))
    length = h["kappa"]/rates
    ll[length < min(lower, length.max())] = -np.inf
    mass = np.exp(ll-ll.max())
    mass /= mass.sum()
    prev_n = int(h.get("seen", 0))
    total = prev_n+len(y)
    center = (prev_n*h.get("regime", 0.)+float(sig.sum()))/total
    variance = (prev_n*h.get("squares", 0.)+float(sig @ sig))/total
    return dict(moments=stats.tolist(), lower=lower, max_rul=max(lower, h["max_rul"]), seen=total, regime=center, squares=variance,
                posterior=np.column_stack((mass, a, b)).tolist(),
                clock=float(mass @ (h["kappa"]/rates)), method=method)


def fit(parent, train, spec):
    if not isinstance(train, TrainingSplit):
        raise ValueError("training data required")
    if not train.get("projected"):
        child = initial(parent, train, spec)
        h = child.meta["signal_v5"]
        r = np.median(np.asarray(h["profiles"])[:, 2])
        h["rates"] = (r*np.linspace(.55, 1.45, 31)).tolist()
        return child
    if spec not in UPDATE.values() or not train["new"].any():
        raise ValueError("new training measurements required")
    child = deepcopy(parent)
    h = child.meta["signal_v5"]
    if h["train"] == train["sha256"]:
        raise ValueError("duplicate release")
    new = train["new"] & (train["x"][:, -1] > 0.)
    if not new.any():
        raise ValueError("no valid gas observations")
    h.update(_posterior(h, train["x"][new], train["y"][new], spec["method"]))
    h["train"] = train["sha256"]
    return child


def predict(h, x):
    if x.ndim != 2 or x.shape[1] != WIDTH or not np.isfinite(x).all():
        raise ValueError("invalid state projection")
    cold, q, signature, sd, fraction, starter, valid = x.T
    if "posterior" not in h:
        return cold.copy()
    mass, a, b = np.asarray(h["posterior"]).T
    rate = np.asarray(h["rates"])
    # Invert the device clock. Below sensor resolution the lower bound
    # comes from the maximum plausible age under that same rate.
    floor = np.exp(-h["kappa"])
    damage = (q[:, None]-a)/np.maximum(b, .1)
    rul = -np.log(np.clip(damage, floor, 1.))/rate
    estimate = rul @ mass
    mean = h["regime"]
    width = np.sqrt(max(0., h["squares"]-mean*mean)+.65**2)
    likelihood = np.exp(-.5*((signature-mean)/width)**2)
    match = likelihood/(likelihood+.08)
    return np.where(valid, np.clip(cold+match*(estimate-cold), 0., h["max_rul"]), starter)


def review(parent, child, train, before, val):
    import drift
    m = train["new"] & (train["x"][:, -1] > 0.)
    x, y = train["x"][m], train["y"][m]
    h, c = (v.meta["signal_v5"] for v in (parent, child))
    # Leave out each newly released measurement from the state used to
    # score it. No validation row is included in any state update.
    estimate = predict(h, x)
    held = []
    for i in range(len(y)):
        mask = np.arange(len(y)) != i
        if mask.any():
            partial = _posterior(h, x[mask], y[mask], c["method"])
            held.append(predict(dict(h, **partial), x[i:i+1])[0])
        else:
            held.append(estimate[i])
    old, new = (float(np.sqrt(np.mean((v-y)**2))) for v in (estimate, np.asarray(held)))
    after = drift.measure(child, val)
    def bounded(key, ratio):
        return key not in before or after[key] <= ratio*before[key]+1.e-8
    safe = bounded("rmse", 1.08) and bounded("worst_loss", 1.10) and bounded("historic_rmse", 1.08)
    # A single audit point near zero has a singular relative error.
    limit = max(1.25*before.get("fresh_rmse", 0.), before["rmse"])
    better = new < old and after.get("fresh_rmse", 0.) <= limit
    recover = after["rmse"] < before["rmse"] and bounded("fresh_rmse", 1.) and new <= 1.10*old
    stable = new <= old*1.05 and after["rmse"] < before["rmse"]
    ok = bool(safe and (better or recover or stable))
    return after, dict(passed=ok, validation=bool(safe), loo_rmse=[old, new],
                       clock=c["clock"], seen=c["seen"], method=c["method"],
                       reason="pass" if ok else "validation" if not safe else "transfer",
                       risk=None if ok else "transfer")


def evidence(parent, train):
    if not isinstance(train, TrainingSplit):
        raise ValueError("training data required")
    h = parent.meta.get("signal_v5", {})
    if not train.get("projected"):
        y = train["y"]
        spans = [np.ptp(y[g]) for g in sections(y)]
        p = parent.predict(train["x"][:, :18])
        return [len(spans), float(np.mean(spans)), float(np.std(spans)), float(np.std(p))]
    new = train["new"]
    x, y = train["x"][new], train["y"][new]
    e = y-predict(h, x)
    return [len(y), h.get("seen", 0), float(np.median(e)), float(np.mean(e < 0.)),
            float(np.ptp(y)), float(np.ptp(x[:, 1])), float(np.median(x[:, 3])),
            float(h.get("clock", h["typical"]))]
