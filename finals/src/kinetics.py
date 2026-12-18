"""Per-flight lifetime and degradation experts fitted only on complete train runs."""
import numpy as np
from evidence import TrainingSplit


def estimate(train, groups, health):
    if not isinstance(train, TrainingSplit) or train.get("projected"):
        raise ValueError("original training data required")
    y = train["y"]
    fits = []
    if 2 <= len(groups) <= 12:
        for g in groups:
            life = y[g].max()
            top = g[y[g] > life-9.]
            middle = g[abs(y[g]-31.) <= 4.]
            if len(top) < 4 or len(middle) < 4 or life < 48.:
                continue
            peak = np.median(health[top])
            rate = (peak-np.median(health[middle]))/(y[top].mean()-y[middle].mean())
            if rate > 1.e-5:
                fits.append([life, peak, rate])
    if len(fits) < 2:
        return None
    length, peak, rate = np.median(fits, axis=0)
    short, long = np.quantile(np.asarray(fits)[:, 0], [.1, .9])
    return dict(length=float(length), peak=float(peak), rate=float(rate), n=len(fits),
                bounds=[float(short), float(long)])


def select(spec, anchor, health, p, consensus, window, signature, risk):
    # Use equal-weight trajectory endpoints even in a short fleet.
    fit = spec["life"]
    lo, hi = fit.get("bounds", (fit["length"], fit["length"]))
    peak, rate = fit["peak"], fit["rate"]
    def curve(length, start, speed):
        age = np.maximum(0., (start-health)/(rate*speed))
        return length-30.*(age/30.)**.8
    fast = curve(lo-4., peak+.02, 1.05)
    slow = curve(hi-4., peak-.015, .95)
    margin = p-consensus+.75*(p-window)+.1*risk+30.*(health-.7)+4.
    weight = np.clip(.5+margin/10., 0., 1.)
    if spec["mode"] == "hard":
        weight = (margin > 0.).astype(float)
    expert = slow+weight*(fast-slow)
    proximity = np.clip((p-30.)/15., 0., 1.)*np.clip((.006-signature)/.01, 0., 1.)
    limit = 6. if spec["mode"] == "cautious" else 12.
    return anchor+.2*proximity*np.clip(expert-anchor, -12., limit)


def transport(head, train, previous):
    """Extrapolate a single cohort from the last two released training windows."""
    local = head["bank"][-1]
    if local["median"] < 39. or not previous or previous.get("mode") != "window":
        return
    fall = previous["median"]-local["median"]
    span = local["span"]
    if not .45*span < fall < 2.*span:
        return
    stride = .6*fall+.4*span
    observed = previous["level"]-local["level"]
    y = train["y"][train["new"]]
    center = .5*(float(y.mean())+local["median"])
    head["velocity"] = dict(target=max(0., center-stride),
                            expected=local["level"]-float(np.clip(observed, 0., 1.4*stride)),
                            stride=stride)


def advance(head, projection, prediction):
    local, speed = head["bank"][-1], head["velocity"]
    p, sig = projection[:, :2].T
    stride = speed["stride"]
    near = np.clip(2.-abs(sig-local["center"])/.022, 0., 1.)
    near *= np.clip(2.-abs(p-speed["expected"])/(1.3*stride), 0., 1.)
    near *= np.clip((local["median"]-22.)/14., 0., 1.)*np.clip((p-12.)/12., 0., 1.)
    if local["center"] > .006:
        near *= np.clip((local["level"]-p-3.)/stride, 0., 1.)
    near *= np.clip((local["level"]-local["median"]+6.)/9., 0., 1.)
    forecast = speed["target"]+.35*np.clip(p-speed["expected"], -stride, stride)
    return prediction+.9*local["gain"]*near*np.clip(forecast-prediction, -.85*stride, .85*stride)
