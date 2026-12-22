"""C only: train-only source trajectories and a local state-space observer."""
import numpy as np


def sensors(p, noise):
    # Static, ascent/descent and transient projections share wear noise.
    q = p[:, 1]/noise
    fused = q+.25*np.clip(p[:, 12]/noise-q, -1., 1.)+.25*np.clip(p[:, 32]-q, -1., 1.)
    return np.column_stack((fused-.2*p[:, 17], p[:, 34], p[:, 33]-p[:, 7]))


def library(sources, noise):
    grid = np.linspace(0., 1., 41)
    curves = []
    for x, y in sources:
        phase = y/max(1., float(y.max()))
        kernel = np.exp(-.5*((phase[None, :]-grid[:, None])/.045)**2)
        values = (kernel/kernel.sum(1, keepdims=True))@sensors(x, noise)
        values[:, 0] = np.maximum.accumulate(values[::-1, 0])[::-1]
        curves.append(values)
    return np.asarray(curves)


def fit(curves, x, y, noise):
    order = np.argsort(-y, kind="stable")
    y = y[order]
    x = x[order]
    z = sensors(x, noise)
    gaps = -np.diff(y)
    stride = max(1., float(gaps.mean()))
    low = float(y[-1])
    period = max(1., (.5*stride+.5*low/20.))
    life = y[0]+period
    grid = np.arange(int(np.ceil(life))+1, dtype=float)
    phase = np.r_[y, grid]/life
    index = np.clip(phase*(curves.shape[1]-1), 0., curves.shape[1]-1.000001)
    i = index.astype(int)
    full = curves[:, i]+(curves[:, i+1]-curves[:, i])*(index-i)[None, :, None]
    # Marginalise the release intercept separately for every source.
    err = z-full[:, :len(y)]
    centers = .5*(err.mean(1)+np.median(err, axis=1))
    paths = full[:, len(y):]+centers[:, None, :]
    scale = np.array([1.2, 4., 1.])
    dev = np.clip((err-centers[:, None, :])/scale, -3., 3.)
    risk = np.mean(dev**2, axis=(1, 2))
    mix = np.exp(-risk)
    mix /= mix.sum()
    curve = np.einsum("s,sij->ij", mix, paths)
    delay = low-grid
    width = max(1., period*2.)
    prior = -.5*(np.maximum(0., delay-4.*period)/width)**2
    prior[delay <= 0.] = -1.e12
    async_prior = -.5*((grid-.70*life)/(.11*life))**2
    hybrid = np.logaddexp(prior-np.log(np.exp(prior).sum()),
                           async_prior-np.log(np.exp(async_prior).sum()))
    return dict(noise=noise, independent=async_prior.tolist(), both=hybrid.tolist(),
                curve=curve.tolist(),
                period=period, risk=float(mix@risk))


def estimate(model, p, mode):
    z = sensors(p, model["noise"])
    path = np.asarray(model["curve"])
    q = (z[:, None, 0]-path[:, 0])/1.2
    loss = q*q
    if mode == "dynamic":
        loss += .35*np.minimum(16., ((z[:, None, 1]-path[:, 1])/4.)**2)
        loss += .2*np.minimum(9., (z[:, None, 2]-path[:, 2])**2)
    key = "independent" if mode=="phase" else "both"
    logp = model[key]-.5*loss
    weight = np.exp(logp-logp.max(1, keepdims=True))
    return weight@np.arange(len(path))/weight.sum(1)


MODES = {"A17": "joint", "A18": "dynamic", "A19": "phase"}
SPECS = {k: dict(method="joint", carry=True, renew="rate", renew38=True, observer=v)
         for k, v in MODES.items()}


def eligible(h, train):
    if ("atlas52" not in h or "posterior" in h or h.get("renewal")
            or not train.get("projected") or train["new"].sum() != 4):
        return False
    x, y = batch(train)
    return bool(x.shape == (4, 35) and (x[:, 6] > 0.).all() and np.isfinite(x).all()
                and np.isfinite(y).all() and 0. < y.min() < y.max() <= 512.
                and np.unique(y).size == len(y))


def batch(train):
    m = train["new"]
    x, y = train["x"][m], train["y"][m]
    order = np.argsort(-y, kind="stable")
    return x[order], y[order]


def evidence(curves, x, y, noise, typical):
    # Rolling origins. The label being predicted never enters its prefix.
    idx = np.argsort(-y, kind="stable")
    x, y = x[idx], y[idx]
    errors = []
    for j in (2, 3):
        model = fit(curves, x[:j], y[:j], noise)
        errors.append([estimate(model, x[j:j+1], mode)[0]-y[j] for mode in MODES.values()])
    loss = np.sqrt(np.mean(np.square(errors), axis=0))
    gaps = -np.diff(y)
    z = sensors(x, noise)
    return dict(level=int(round(10*y.mean()/max(typical, 1.))),
                step=int(round(gaps.mean())), uneven=int(np.ptp(gaps)),
                wear=int(round(2*(z[-1, 0]-z[0, 0]))),
                response=int(round(np.ptp(z[:, 1]))),
                prefix=np.rint(loss).astype(int).tolist())


def observation(ctx):
    from rate_v38 import SPECS as rate
    return dict(task="C", signal="update", typed=True, word=True, lean=True,
                robust=True, voluntary=True, atlas=ctx, choices={**rate, **SPECS, "A8": None})


def prepare(curves, x, y, noise, mode):
    model = fit(curves, x, y, noise)
    # A familiar release supports two correlated estimates. Give the incumbent
    # a stronger vote there and the new fit more mass under covariate shift.
    trust = .35+.65*float(np.clip(2.*x[:, 8].mean(), 0., 1.))
    # Remove the correlated operating modes of the current release.
    # The identity prior is in units of the source whitening transform.
    z = x[:, 20:32]-x[:, 20:32].mean(0)
    precision = np.linalg.inv(np.eye(12)+z.T@z/max(1, len(z)-1))
    model.update(mode=mode, trust=trust, precision=precision.tolist(), regime=float(x[:, 2].mean()),
                 center=x[:, 20:32].mean(0).tolist(),
                 start=float(sensors(x, noise)[:, 0].mean()))
    return model


def correction(model, p, base):
    # Retain the incumbent on other engines and outside local wear support.
    residual = p[:, 20:32]-model["center"]
    distance = np.sum((residual@model["precision"])*residual, axis=1)/12.
    age = sensors(p, model["noise"])[:, 0]-model["start"]
    shift = np.clip(abs(model["regime"])-1., 0., 1.)
    near = (p[:, 6] > 0.) & (distance < 2.5) & (age < 20.)
    step = np.zeros(len(p))
    if near.any():
        trust = np.clip(2.-age[near]/10., 0., 1.)/(1.+(distance[near]/(1.5-.7*shift))**5)
        # A forecast of further degradation is unsafe at or before the
        # calibration origin on engines with a displaced operating point.
        progress = np.clip((age[near]-.5)/2., 0., 1.)
        trust *= 1.-shift*(1.-progress)
        forecast = estimate(model, p[near], model["mode"])
        step[near] = trust*(forecast-base[near])
    return step


def apply(model, p, base):
    return base+model["gain"]*correction(model, p, base)


def admit(model, p, base, val, caps):
    import drift
    delta = correction(model, p, base)
    for fraction in (1., .75, .5, .375, .25, .125):
        gain = model["trust"]*fraction
        trial = drift.score_projection({}, val, base+gain*delta)
        if caps and all(trial[k] <= bound+1.e-8 for k, bound in caps.items()):
            return gain, trial
    return 0., None


def review(parent, child, train, val, result, verdict, mode):
    import device_state
    h = child.meta["signal_v5"]
    rate = verdict.get("rate", {})
    audit = verdict["atlas52"] = dict(mode=mode, gain=0., reason="incumbent")
    # Decide on a provisional estimate independently of the clock.
    # Never inherit weights or consumed keys from a rejected fit.
    accepted = verdict["passed"] and verdict["validation"]
    if accepted and ("terminal" in h or not h.get("renewal")):
        return result, verdict
    if not accepted:
        h = parent.meta["signal_v5"]
    x, y = batch(train)
    curves = np.asarray(h["atlas52"])
    noise = max(.001, h["noise"])
    model = prepare(curves, x, y, noise, mode)
    ctx = evidence(curves, x, y, noise, h["typical"])
    audit.update(ctx, risk=model["risk"], ceiling=model["trust"], incumbent=result["rmse"])
    error = ctx["prefix"][list(MODES.values()).index(mode)]
    if error > max(6., 3.*model["period"]) or model["risk"] > 4.:
        audit["reason"] = "prefix"
        return result, verdict
    p = val["x"]
    base = device_state.predict(h, p)
    caps = rate.get("limits") if accepted else None
    if not accepted:
        model["trust"] = 1.
    if not caps:
        import drift
        anchor = drift.score_projection(h, val, base)
        caps = dict(rmse=1.15*anchor["rmse"], worst_loss=1.25*anchor["worst_loss"])
        if "historic_rmse" in anchor:
            caps.update(historic_rmse=1.05*anchor["historic_rmse"],
                        fresh_rmse=anchor["fresh_rmse"]+model["period"])
        audit.update(limits=caps, incumbent=anchor["rmse"])
    gain, trial = admit(model, p, base, val, caps)
    audit.update(gain=gain, reason="accepted" if gain else "caps")
    if gain:
        if not accepted:
            from copy import deepcopy
            h = deepcopy(h)
            h.update(renewal={"independent52": True}, renew_method="rate", train=train["sha256"])
            child.meta["signal_v5"] = h
            audit["clock_veto"] = verdict.get("reason")
            verdict.update(temporary=True, renew="rate", passed=True, validation=True,
                           reason="observer_only", risk=None)
            verdict.setdefault("rate", {}).update(overlay=True, active=False)
        verdict["temporary_rmse"] = trial["rmse"]
        model["gain"] = gain
        h["renewal"]["observer52"] = model
        audit.update(rmse=trial["rmse"], fresh=trial.get("fresh_rmse"))
        return trial, verdict
    return result, verdict
