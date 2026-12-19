"""Train-only fleet curves, cold uncertainty and a temporary cohort forecast for C."""
import numpy as np
from cold_start import _gas, fit_guard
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
    z = _gas(head, train["x"][:, 46:81])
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
    from routing import fit_response
    from kinetics import estimate
    life = estimate(train, groups, -.95*z[:, 2]-.05*thermal[:, 0])
    from trajectory import fit_curves
    curves = fit_curves(train, groups, z)
    return dict(curves=curves, life=life, response=fit_response(head, train), mode=head["spec"]["fleet"], lines=lines, contrast=guard,
                lower=float(q10), scale=max(.001, float(q50-q10)))


def arrival(head, train):
    """Condition the first local forecast on the observed wear sensitivity."""
    if not isinstance(train, TrainingSplit) or not train.get("projected"):
        raise ValueError("expected a released training split")
    mask = train["new"]
    x, y = train["x"][mask], train["y"][mask]
    state = head["bank"][-1]
    if len(y) < 4 or x.shape[1] != 4 or state["level"] < .45*head["max_rul"]:
        return
    # Positive divergence routes to independent fleet lines. Track the
    # window derivative there, while recording both observed residuals.
    deployed = x[:, 3] if state["center"] < .006 else x[:, 2]
    residual = y-deployed
    # A plateau has nearly constant predicted life despite moving labels.
    # Shrink the measured slope toward a partial response in small cohorts.
    u = y-y.mean()
    ridge = .25*state["span"]**2
    slope = float(_clip((u @ (deployed-deployed.mean())+.35*ridge)/(u @ u+ridge)))
    # Shrink the range estimate toward a proportional remaining-life prior.
    # A denser release gives more weight to the observed range.
    reliability = len(y)/(len(y)+9.)
    stride = reliability*.72*state["span"]+(1.-reliability)*.22*y.mean()
    target = y.mean()-stride
    head["bridge"] = dict(deployed_error=float(np.median(y-x[:, 3])),
                          target=float(max(0., target)), slope=slope, stride=float(stride),
                          centre=float(np.median(deployed)), error=float(np.median(residual)),
                          consistent=float(_clip(4.*np.mean(residual < 0.)-3.)))


def adjust(head, projection, original):
    """Transient readout only. Later windows keep the same recursive baseline."""
    local = head["bank"][-1]
    b = head["bridge"]
    p, s, window, cold = projection.T
    if local["center"] >= .006:
        cold = window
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
    # A short fitted slope can saturate. Unanimous negative residuals
    # still support a bounded downward adjustment above the cohort target.
    pressure = b["consistent"]*_clip(-b["error"]/spread)*_clip((original-target)/spread)
    drift = np.maximum(drift, .65*pressure)
    trust = local["gain"]*np.maximum(advance, drift)
    if head.get("cold_readout") and local["center"] < 0:
        # A temporary forecast can use observed progress independently of
        # the persistent gain. Require both clocks after underprediction.
        progress = (b["centre"]-cold)/b["stride"]
        evidence = _clip(advance+progress) if b["error"] < 0 else advance*_clip(progress)
        trust = np.maximum(trust, evidence)
    mix = .85*near*trust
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
                np.median(x[:, 3]-x[:, 2]), np.median(y-x[:, 3]))]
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
