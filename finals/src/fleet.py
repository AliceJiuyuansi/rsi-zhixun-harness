"""Train-only fleet curves, cold uncertainty and a temporary cohort forecast for C."""
import numpy as np
from cold_start import _gas, fit_guard, protect
from evidence import TrainingSplit


def _clip(a):
    return np.clip(a, 0., 1.)


def _sections(y):
    # Positive jumps separate complete life trajectories in the public fit split.
    # No position, trajectory index or label is used at prediction time.
    return np.split(np.arange(len(y)), np.flatnonzero(np.diff(y) > 0.)+1)


def fit(head, train, thermal):
    if not isinstance(train, TrainingSplit) or train.get("projected"):
        raise ValueError("expected original training rows")
    y = train["y"]
    lines = []
    guard = fit_guard(head, train)
    if guard is None:
        return None
    z = _gas(head, train["x"][:, 46:])
    axis = -.9*z[:, 2]-.1*thermal[:, 0]
    groups = _sections(y)
    if 2 <= len(groups) <= 12:
        for group in groups:
            active = group[y[group] > 30.]
            if len(active) < 8:
                continue
            mean = axis[active].mean()
            dx = axis[active]-mean
            slope = dx @ (y[active]-y[active].mean()) / (.01 + dx @ dx)
            if slope > 0:
                lines.append([float(slope), float(y[active].mean()-mean*slope)])
    signature = thermal[:, 1]-thermal[:, 0]
    ref = signature[y > 30.]
    q10, q50 = np.quantile(ref, [.1, .5])
    return dict(mode=head["spec"]["fleet"], lines=lines, contrast=guard,
                lower=float(q10), scale=max(.001, float(q50-q10)))


def predict(head, gas, thermal, ref, signature, consensus, window):
    spec = head["fleet"]
    if len(spec["lines"]) < 2:
        return consensus.copy()
    live = (ref > 32.) & gas.any(axis=1)
    if not live.any():
        return window.copy()
    z = _gas(head, gas[live])
    axis = -.9*z[:, 2]-.1*thermal[live, 0]
    slopes, offsets = np.asarray(spec["lines"]).T
    curves = axis[:, None]*slopes + offsets
    low, mean = curves.min(1), curves.mean(1)
    spread = np.ptp(curves, axis=1)
    p, s, c, v = ref[live], signature[live], consensus[live], window[live]
    support = head["support"]
    distance = np.linalg.norm(z @ support["transform"], axis=1)/support["radius"]
    fit = spec["contrast"]
    innovations = (z - np.column_stack((np.ones(len(z)), z[:, 2])) @ fit["coef"])/fit["scale"]
    delta = (innovations[:, [1, 7]] - innovations[:, [6, 8]]).clip(-1., 1.)
    # Separate a saturation of the thermal model from a shifted gas path.
    # The latter uses the fitted ensemble directly, with a lower bound on
    # the weight of the short-life trajectory for out-of-support observations.
    agreement = _clip((c-p+1.)/3.)
    saturated = _clip((p-55.)/6.)
    centre = .9*v + .1*mean + 15.*(-z[:, 2]-.60)
    centre += spread*(.20*agreement - .30*saturated)
    centre -= 2.*delta[:, 0]+2.*delta[:, 1]
    # Below the fleet's lower decile the thermal channels disagree.
    # A one-sided stress estimate charges the unseen regime for peer uncertainty.
    excursion = _clip((spec["lower"]-s)/spec["scale"])
    conservative = np.minimum(c, low) - spread*excursion
    # A short-life extrapolation needs supporting evidence from both
    # the gas prior and the temperature residual, not temperature alone.
    gap = _clip((p-c)/3.)
    risk = excursion*saturated*gap
    if spec["mode"] == "consensus":
        # Use the cross-sensor consensus when the plateau and gas model
        # disagree. Estimate a one-sided interval across the fitted peers.
        conflict = _clip((p-low)/np.maximum(spread, 1.))
        tail = _clip((spec["lower"] + spec["scale"] - s)/spec["scale"])
        risk = np.maximum(risk, saturated*gap*tail*conflict)
        conservative = np.minimum(c, low) - np.minimum(spread, .20*head["max_rul"])
        centre += gap*conflict*(np.minimum(low, c)-centre)
    if spec["mode"] == "lower":
        risk = np.maximum(risk, .8*saturated)
    centre = np.minimum(centre, c+5.+9.*agreement)
    centre += risk*np.minimum(conservative-centre, 0.)
    shifted = mean + _clip((distance-1.5)/2.)*(low-mean)
    centre += _clip((s-.002)/.016)*(shifted-centre)
    result = window.copy()
    result[live] += _clip((p-32.)/14.)*(centre-v)
    if spec["mode"] in ("adaptive", "consensus"):
        # Inside fleet support the existing gas contrast is the lower-variance
        # estimator. Between regimes interpolate, avoiding a discrete switch.
        base = protect(dict(head, guard=fit), gas, thermal, ref, signature, consensus, window)
        trust = (1.-_clip((s-.002)/.016))*(1.-risk)
        # The high endpoint is informative when the two models agree
        # on long life even though the thermal kernel is flat.
        base[live] += .45*spread*saturated*_clip((c-p+1.)/3.)
        if spec["mode"] == "consensus":
            trust *= 1.-gap*conflict
        result[live] += trust*(base[live]-result[live])
    return result.clip(0., head["max_rul"])


def arrival(head, train):
    """Condition the first local forecast on the observed wear sensitivity."""
    if not isinstance(train, TrainingSplit) or not train.get("projected"):
        raise ValueError("expected a released training split")
    mask = train["new"]
    x, y = train["x"][mask], train["y"][mask]
    state = head["bank"][-1]
    if len(y) < 4 or x.shape[1] != 4 or state["level"] < .45*head["max_rul"]:
        return
    residual = y-x[:, 2]
    # A plateau has nearly constant predicted life despite moving labels.
    # Shrink the measured slope toward a partial response in small cohorts.
    u = y-y.mean()
    ridge = .25*state["span"]**2
    slope = float(_clip((u @ (x[:, 2]-x[:, 2].mean())+.35*ridge)/(u @ u+ridge)))
    # Shrink the range estimate toward a proportional remaining-life prior.
    # A denser release gives more weight to the observed range.
    reliability = len(y)/(len(y)+9.)
    stride = reliability*.72*state["span"]+(1.-reliability)*.22*y.mean()
    target = y.mean()-stride
    head["bridge"] = dict(target=float(max(0., target)), slope=slope, stride=float(stride),
                          centre=float(np.median(x[:, 2])), error=float(np.median(residual)))


def adjust(head, projection, original):
    """Transient readout only. Later windows keep the same recursive baseline."""
    local = head["bank"][-1]
    b = head["bridge"]
    p, s, cold = projection[:, :3].T
    near = _clip(2.-abs(s-local["center"])/.022)*_clip(2.-abs(p-local["level"])/20.)
    near *= _clip((p-26.)/16.)*_clip((local["level"]-35.)/15.)
    target = b["target"]
    spread = local["span"]
    expected = b["centre"] - b["slope"]*b["stride"]
    estimate = target + .25*np.clip(cold-expected, -spread, spread)
    # A still-healthy sample in the original cohort should not be aged twice.
    advance = _clip((local["level"]-p+1.5)/5.)
    # When overestimation is large relative to the cohort spread,
    # a flat reference is weak evidence against further wear.
    drift = _clip(-b["error"]/max(spread, 1.))*(1.-b["slope"])
    mix = .85*near*local["gain"]*np.maximum(advance, drift)
    return (original+mix*np.clip(estimate-original, -spread, spread)).clip(0., head["max_rul"])


def evidence(parent, train):
    """Dispersion of training lifetimes and errors. No labels from validation."""
    if not isinstance(train, TrainingSplit):
        raise ValueError("training sample required")
    if train.get("projected"):
        mask = train["new"]
        x, y = train["x"][mask], train["y"][mask]
        if x.shape[1] < 4 or not len(x):
            return []
        return [round(float(k), 1) for k in (np.ptp(y), np.ptp(x[:, 2]),
                np.median(x[:, 3]-x[:, 2]), np.median(y-x[:, 2]))]
    y = train["y"]
    p = parent.predict(train["x"][:, :18])
    lengths = [np.ptp(y[g]) for g in _sections(y)]
    upper = y >= np.quantile(y, .75)
    return [round(float(k), 1) for k in (len(lengths), np.median(lengths),
            np.ptp(lengths), np.std(p[upper]), np.median(y[upper]-p[upper]))]

def retain(head, x, value):
    """Keep a shifted cold regime outside all accepted local windows."""
    coverage = np.zeros(len(x))
    for local in head["bank"]:
        close = _clip(2.-abs(local["center"]-x[:, 1])/.010)
        coverage = np.maximum(coverage, close)
    weight = (1.-coverage)*_clip((x[:, 1]-.005)/.010)
    return value + weight*(x[:, 3]-value)
