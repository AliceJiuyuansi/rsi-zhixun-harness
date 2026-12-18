"""Stateless regime inference for C. No identifiers or evaluation sequence."""
import numpy as np
from c_inverse import _decode
from cold_start import _gas, protect
from evidence import TrainingSplit


def ramp(x):
    return np.clip(x, 0., 1.)


def _motion(head, x):
    moments = x[:, 81:].reshape(-1, 2, 35)
    beta = _decode(head["inverse_c"]["data"])[0]
    residual = moments[:, :, 26:] - moments[:, :, :26] @ beta
    return np.column_stack((residual[:, 0, 8], residual[:, 0, 5], residual[:, 1, 8]))


def fit_response(head, train):
    if not isinstance(train, TrainingSplit) or train.get("projected"):
        raise ValueError("original training rows required")
    r = _motion(head, train["x"][train["y"] > 30.])
    return dict(mean=r.mean(0).tolist(), scale=r.std(0).clip(1.e-9).tolist())


def gate(risk, mode):
    w = ramp(.5 + risk/20.)
    if mode == "hard":
        return (w > .5).astype(float)
    if mode == "soft":
        return w
    return np.where(w > .8, 1., np.where(w < .2, 0., w))


def route(head, x, thermal, p, signature, consensus, window):
    spec = head["fleet"]
    gas = x[:, 46:81]
    base = protect(dict(head, guard=spec["contrast"]), gas, thermal, p, signature, consensus, window)
    z = _gas(head, gas)
    response = spec["response"]
    motion = ((_motion(head, x)-response["mean"])/response["scale"]) @ [.6, .2, .2]
    # Stage one: classify faster vs slower degradation using discrepancies
    # between independent estimates and within-flight load sensitivity.
    over = p-base
    risk = p-consensus + .5*over - 3. - 12.*motion.clip(-2., 2.)
    weight = gate(risk, spec["mode"])
    # Stage two: bounded local experts. Do not extrapolate into late life.
    health = -.95*z[:, 2]-.05*thermal[:, 0]
    short = np.clip(38.+175.*(health-.7), base-22., base+4.)
    long = np.clip(65.+100.*(health-.7), base-8., base+12.)
    high = ramp((p-42.)/16.)
    active = ramp((p-30.)/15.)*(1.-ramp((signature-.002)/.013))
    target = weight*short+(1.-weight)*long
    result = base+active*(high*.6*(target-base)-3.*ramp(over/8.)*(1.-high))
    below = ramp((spec["lower"]-signature)/spec["scale"]-1.)
    below = np.maximum(below, .45*ramp(over/10.)*ramp(risk/6.))
    if spec["mode"] == "cautious":
        below = np.maximum(below, ramp(over/10.))
    result -= high*below*np.clip(result-short, 0., 10.)
    if spec.get("life"):
        from kinetics import select
        result = select(spec, result, health, p, consensus, window, signature, risk)
    # Distinct positive thermal divergence: route to the fitted fleet lines.
    if spec["lines"]:
        axis = -.9*z[:, 2]-.1*thermal[:, 0]
        slopes, intercepts = np.asarray(spec["lines"]).T
        curves = axis[:, None]*slopes+intercepts
        mean = curves.mean(1)
        support = head["support"]
        distance = np.linalg.norm(z @ support["transform"], axis=1)/support["radius"]
        shifted = mean+ramp((distance-1.5)/2.)*(curves.min(1)-mean)
        other = window+ramp((p-32.)/14.)*(shifted-window)
        result += ramp((signature-.002)/.016)*(other-result)
    return np.where(gas.any(1), result, window).clip(0., head["max_rul"])


def calibrate(head, train):
    if not isinstance(train, TrainingSplit) or not train.get("projected"):
        raise ValueError("released training rows required")
    mask = train["new"]
    err = train["x"][mask, 2]-train["y"][mask]
    local = head["bank"][-1]
    local["method"] = "glide"
    head["glide"] = float(ramp(np.median(err)/local["span"])*ramp(4.*np.mean(err > 0.)-3.))


def glide(local, projection, original):
    """One readout, outside the persistent recursion. Require consistent bias."""
    p, s = projection[:, :2].T
    near = ramp(2.-abs(s-local["center"])/.022)*ramp(2.-abs(p-local["level"])/20.)
    mix = local["glide"]*local["gain"]*near*ramp((p-30.)/16.)
    return original + mix*np.clip(local["forecast"]-original, -local["span"], 0.)
