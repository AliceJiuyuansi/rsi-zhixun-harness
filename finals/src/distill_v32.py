"""Distil C fleet integration into a verified piecewise linear student.

Train on the source teacher's conditional moments. During a query use only
the current flight and the checkpoint. Untrusted intervals use the teacher.
"""
import base64
from functools import lru_cache
import math

import numpy as np

from baselines.data import decode_signal, signal_features, _signal_schema
import device_prior
from evidence import TrainingSplit
import flight
import life_state as core
import sysid_v30 as sysid


def _teacher(h, q):
    # Before clipping, the conditional mean is affine in the normalized
    # regime distance d, and its variance is quadratic in d. Distil the
    # three necessary nodes, not an expensive two-dimensional surface.
    t = dict(h, max_rul=1.e12)
    values = [core._population_rul(t, q, np.full_like(q, (1.75+d)/1.5),
                                   np.zeros_like(q)) for d in (0., .5, 1.)]
    grid = np.linspace(-4., 4., 17)
    mass = np.exp(-.125*grid**2)
    mass /= mass.sum()
    query = q[:, None]+h["resolution"]*grid
    forecasts = [np.interp(query, *line) @ mass for line in h["curves"]]
    # The trust test below is in cycles, including sd and phase.
    return np.column_stack((values[0][0], values[2][0], values[0][1],
                            values[1][1], values[2][1], values[0][2]*h["typical"],
                            *forecasts))


def fit(model, train, groups):
    """Use training-supported wear only. Keep no examples or labels."""
    if not isinstance(train, TrainingSplit) or train.get("projected"):
        raise ValueError("unprojected training flights required")
    h = model.meta["signal_v5"]
    x = train["x"][np.concatenate(groups)]
    q = (core._flight(h, x)-h["mean"]) @ h["axis"]-h["origin"]
    scale = max(1.e-5, h["resolution"])
    lo, hi = np.arcsinh(np.array([q.min(), q.max()])/scale)
    # More resolution near the weak-wear region than at end of life.
    cells = 288
    grid = scale*np.sinh(np.linspace(lo, hi, cells*2+1))
    labels = _teacher(h, grid)
    if not np.isfinite(labels).all() or hi <= lo:
        raise ValueError("invalid student targets")
    # Distil even nodes, reserve the interleaved midpoints for an
    # empirical confidence test. This is not a uniform error bound.
    knots = labels[::2].astype("<f4")
    estimate = .5*(knots[:-1]+knots[1:])
    error = np.max(np.abs(estimate-labels[1::2]), axis=1)
    table = np.column_stack((knots, np.r_[error, 0.])).astype("<f4")
    return dict(scale=float(scale), lo=float(lo), step=float((hi-lo)/cells),
                coeff=base64.b64encode(table.tobytes()).decode("ascii"))


@lru_cache(maxsize=2)
def _coefficients(encoded, width):
    # Cache immutable parameters only, never a flight or its result.
    data = np.frombuffer(base64.b64decode(encoded, validate=True), dtype="<f4")
    return data.reshape(-1, width)


def _student(h, q, distance):
    par = h["student"]
    loc = (math.asinh(q/par["scale"])-par["lo"])/par["step"]
    table = _coefficients(par["coeff"], 7+len(h["curves"]))
    if not 0. <= loc < len(table)-1:
        return None
    i = int(loc)
    if table[i, -1] > .005:
        return None
    a = table[i, :-1].astype(float)
    a += (loc-i)*(table[i+1, :-1]-a)
    d = min(1., max(0., 1.5*distance-1.75))
    center = min(h["max_rul"], max(0., a[0]+d*(a[1]-a[0])))
    var = ((1.-d)*(1.-2.*d)*a[2]**2 + 4.*d*(1.-d)*a[3]**2
           + d*(2.*d-1.)*a[4]**2)
    if var < 0.:
        return None
    return center, math.sqrt(var), a[5]/h["typical"], a[6:]


def _state(model, h, x, exact):
    z = core._flight(h, x)-h["mean"]
    q = z @ h["axis"]-h["origin"]
    modes = z @ h["auxiliary"]
    distance = np.linalg.norm(modes, axis=1)/h["radius"]
    result = None if exact else _student(h, q[0], distance[0])
    _, logits = model.forward(model.normalized(x[:, :18]))
    starter = np.maximum(0., logits[:, 0]*model.meta["target_scale"]+model.meta["target_mean"])
    if result is None:
        center, sd, phase = core._population_rul(h, q, distance, starter)
        risk = device_prior.predict(h, q, modes, center, phase)
        p = np.column_stack((center, q, modes[:, 0], sd, phase, starter, np.ones(1)))
    else:
        center, sd, phase, forecasts = result
        p = np.array([[center, q[0], modes[0, 0], sd, phase, starter[0], 1.]])
        risk = device_prior.infer(h, modes, forecasts[None], p[:, 4], p[:, 0])
    return p, z, risk, result is not None


def validation(model, x):
    """Cache the deployed estimator's immutable features for validation only.

    Reuse the single-flight confidence decision. Keep all dynamic columns
    so a later checkpoint can activate a different subset of the curves.
    All fitting and evidence still use the exact training projection.
    """
    import device_state as fleet
    h = model.meta["signal_v5"]
    import censor_v40
    x = censor_v40.restore(h, x)
    rows = []
    for row in x:
        values = row[None]
        if row[-1] <= 0.:
            rows.append(fleet.project(model, values)[0])
            continue
        p, z, risk, _ = _state(model, h, values, exact=False)
        rows.append(fleet._profile(h, values, p, z, *risk)[0])
    return np.asarray(rows)


def predict(model, inputs, *, exact=False, audit=None):
    """Predict one flight using the same decoder, safety checks and readout."""
    import device_state as fleet
    h = model.meta["signal_v5"]
    signal = decode_signal(inputs)
    if signal.ndim != 2:
        raise ValueError("expected v4 flight")
    baseline = signal_features(inputs, signal)
    names = tuple(sorted(baseline))
    if list(_signal_schema(names)) != model.meta["paths"]:
        raise ValueError("prediction feature schema differs from checkpoint")
    count = inputs["sample_count"]
    deferred = {}
    x = np.empty((1, 257))
    x[0, :18] = [baseline[k] for k in names]
    x[0, 18:] = flight.observe(signal, counts=count, deferred=deferred)
    if not deferred:
        return float(model.predict(x)[0])
    import censor_v40
    clean = censor_v40.restore(h, x)
    if clean is not x:
        # Deferred FIR columns are still zero. Add the uncorrected
        # intercepts to the already subtracted sensor contribution.
        clean[0, 219:255] += sysid.observe(signal, count, **deferred)
        p, z, risk, used = _state(model, h, clean, exact)
        if audit is not None:
            audit.update(student=used, curves=3, sensor_repaired=True)
        return float(fleet.predict(h, fleet._profile(h, clean, p, z, *risk))[0])
    p, z, risk, used = _state(model, h, x, exact)
    carry = h.get("carry")
    if ("posterior" in h and "health" in h and h["spec"].get("sensor") == "pulse"
            and not h.get("regional") and not h.get("limit_only")
            and (not h.get("renewal") or h.get("renew_method") in ("local", "balance", "pace"))
            and (not carry or p[0, 4] <= .5 or p[0, 1]/max(.001, h["noise"]) >= 12.
                 or carry["phase"] <= .58)):
        # The local posterior reads only columns 0..7 outside the support
        # of lifetime_v32.read's weak-wear term. Other policies keep the
        # original full profile, including all first-release dynamics.
        profile = np.zeros((1, fleet.projection_width(h)))
        profile[:, :7] = p
        profile[:, 0] = risk[0]
        profile[:, 7] = fleet.thermal.score(h, z, p[:, 1])
        if audit is not None:
            audit.update(student=used, curves=0)
        return float(fleet.predict(h, profile)[0])
    if ((("engine" in h or "independent" in h or "response38" in h) and "posterior" not in h)
            or (h.get("renew_method") in ("arrival", "rate") and h.get("renewal"))):
        # All channel responses are available to the selected cold estimator.
        x[0, 219:255] = sysid.observe(signal, count, **deferred)
        if audit is not None:
            audit.update(student=used, curves=3)
        return float(fleet.predict(h, fleet._profile(h, x, p, z, *risk))[0])
    # Defer the three expensive dynamic columns until their gains are known.
    prior = h.copy()
    prior.pop("sysid")
    profile = fleet._profile(prior, x, p, z, *risk)
    active = ((False, False, False) if "posterior" in h and not h.get("carry")
              else sysid.active(h, profile[0]))
    cold = "innovation" in h and "posterior" not in h
    if cold:
        active = fleet.innovation.active(profile, active)
    p = np.zeros((1, fleet.projection_width(h)))
    p[:, :14] = profile
    if any(active):
        dynamics = sysid.observe(signal, count, **deferred, active=active)
        p[:, 14:17] = sysid.predict(h["sysid"], dynamics[None])
        x[0, 219:255] = dynamics
    if cold:
        p[:, 17] = fleet.innovation.correction(h, p, x)
        if "scale" in h:
            import cold_v35
            p[:, 18] = cold_v35.project(h, x, p)
    if audit is not None:
        audit.update(student=used, curves=int(sum(active)))
    return float(fleet.predict(h, p)[0])
