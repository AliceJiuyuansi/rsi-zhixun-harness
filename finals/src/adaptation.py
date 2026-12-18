"""Frozen readout, transport uncertainty and bounded train-only local corrections."""
import numpy as np


def fit_support(gas, inverse):
    """Whiten gas residuals orthogonal to the leading shared direction."""
    from c_inverse import _decode
    beta = _decode(inverse["data"])[0]
    residual = gas[:, 26:] - gas[:, :26] @ beta
    mean, scale = residual.mean(0), residual.std(0).clip(1e-9)
    z = (residual-mean)/scale
    _, s, vt = np.linalg.svd(z, full_matrices=False)
    transform = vt[1:].T / (s[1:]/np.sqrt(len(z))).clip(1e-6)
    radius = np.quantile(np.linalg.norm(z @ transform, axis=1), .80)
    return dict(mean=mean.tolist(), scale=scale.tolist(), transform=transform.tolist(),
                radius=max(float(radius), 1e-6))


def transport(head, gas, estimate, prior):
    """Single-flight distance. Never derive a statistic from neighbouring queries."""
    from c_inverse import _decode
    support = head["support"]
    valid = gas.any(axis=1) & (estimate > 30)
    if not valid.any():
        return estimate
    x = gas[valid]
    beta = _decode(head["inverse_c"]["data"])[0]
    z = (x[:, 26:] - x[:, :26] @ beta - support["mean"])/support["scale"]
    distance = np.linalg.norm(z @ support["transform"], axis=1)
    weight = .25*np.clip(distance/support["radius"]-1, 0, 1)
    p = estimate[valid]
    out = estimate.copy()
    out[valid] += weight*np.clip((p-30)/15, 0, 1)*(prior[valid]-p)
    return out.clip(0, head["max_rul"])


def reference(head, p):
    # The forward bias persists after every local fit and is applied exactly once.
    return np.clip(p-head.get("forward_half", 0.), 0, head["max_rul"])


def summary(head, train):
    from evidence import TrainingSplit
    if not isinstance(train, TrainingSplit) or not train["projected"] or not train["new"].any():
        raise ValueError("new training projections required")
    mask = train["new"]
    p, signature = train["x"][mask, :2].T
    y = train["y"][mask]
    p = reference(head, p)
    center, level = np.median(signature), np.median(p)
    return dict(center=float(center), level=float(level), spread=float(np.median(abs(signature-center))),
                mad=float(np.median(abs(p-level))), residual=float(np.median(y-p)),
                over=float(np.mean(p > y)), median=float(np.median(y)),
                span=float(2*(np.quantile(y, .75)-np.quantile(y, .25))), q25=float(np.quantile(y, .25)), count=len(y))


def calibrate(task, head, train, spec):
    stats = summary(head, train)
    engine = task == "C"
    power = spec["strength"]
    limit = .32*head["max_rul"]
    spread = stats["spread"]
    local = dict(center=stats["center"], level=stats["level"],
                 width=float(np.clip(spread, .006, .025)) if engine else max(.035, 3*spread),
                 radius=max((.5 if engine else .14)*head["max_rul"], 2.5*stats["mad"]),
                 offset=float(power*np.clip(stats["residual"], -limit, limit)))
    if engine:
        envelope = spec["method"] == "envelope" and stats["count"] >= 4
        local["offset"] = float(np.clip(local["offset"], -10 if envelope else -5, 5))
        # A full upward correction is evidence against a one-sided ceiling.
        if envelope and stats["residual"] < 5:
            local["upper"] = stats["q25"]
        # Estimate a cohort span from training labels alone. No row index,
        # future observations, validation labels or persistent sample identifiers.
        # Even a weak shift can leave a large systematic high bias. Allow
        # a localized forecast only with enough consistent training evidence.
        persistent = (spec["method"] == "shift" and stats["count"] >= 4
                      and stats["over"] >= .9 and stats["residual"] < -10)
        # At saturation the median bias can flip sign across small samples.
        # Require some overestimates before acting on mixed evidence.
        mixed = (envelope and stats["level"] > 58 and stats["residual"] < 5
                 and stats["over"] >= .25)
        if ((envelope or persistent) and "healthy_q98" in head and stats["level"] > 45
                and (stats["residual"] < 0 or mixed) and 1 <= stats["span"] <= 24
                and spread <= .015):
            local.update(forecast=max(0., stats["median"]-stats["span"]), width=.0065)
            if envelope and head.get("consensus") and stats["residual"] < 0 and stats["over"] >= .75:
                local["downstream"] = max(0., stats["median"] - 1.35*stats["span"])
        # Retain a bounded, decaying correction only outside the new neighbourhood.
        head["bank"] = (head.get("bank", []) + [local])[-4:]
    else:
        # Estimate the next cohort only from the newly released training
        # targets. Suppress extrapolation on short or heterogeneous batches.
        life = head["max_rul"]
        if (stats["count"] >= 24 and 0 < stats["span"] <= .16*life
                and spread <= .035 and stats["level"] > 0):
            local.update(radius=max(.22*life, 2.5*stats["mad"]),
                         target=max(0., stats["median"]-.7*stats["span"]),
                         mix=.65*min(1., stats["level"]/(.08*life)))
        head["bank"] = [local]
    head["train"] = train["sha256"]


def cold_consensus(head, p, signature, thermal, initial):
    """Disagreement between thermal and gas estimates gates a bounded MLP correction."""
    lift = predict("C", head, np.column_stack((p, signature))) - p
    weight = np.clip((thermal-p)/2, 0, 1)*np.clip((p-42)/16, 0, 1)
    weight *= np.clip((.006-signature)/.01, 0, 1)
    return (p + .35*weight*np.clip(initial-p, -32, 0) + .4*(1-weight)*lift).clip(0, head["max_rul"])


def predict(task, head, projection):
    raw, signature = projection[:, :2].T
    p = reference(head, raw)
    if task == "C" and "healthy_q98" in head and not head.get("bank"):
        if projection.shape[1] == 3:
            return projection[:, 2].copy()
        # Sensor inversion saturates at high health. A bounded train-tail
        # estimate is used only until local evidence has been accepted.
        weight = np.clip((p-56)/9, 0, 1)*np.clip((72-p)/6, 0, 1)
        weight *= np.clip((.003-signature)/.012, 0, 1)
        weight *= np.clip((signature+.045)/.015, 0, 1)
        return p + weight*np.clip(head["healthy_q98"]-p, 0, 10)
    delta = 0.
    for local in head.get("bank", []):
        distance = np.abs(signature-local["center"])/local["width"]
        shift = local["offset"]
        if task == "B" and "mix" in local:
            shift = shift + local["mix"]*(local["target"]-p-shift)
        if task == "C":
            distance = np.maximum(distance-1., 0.)
            fade = np.clip((p-20)/18, 0, 1)
            shift = np.maximum(shift, -5-5*fade)
            if "upper" in local:
                limit = -np.clip(p-local["upper"], 0, 10)
                shift += fade*np.minimum(limit-shift, 0.)
            if "forecast" in local:
                projected = np.clip(local["forecast"]-p, -12, 0)
                shift += .9*np.clip((p-26)/17, 0, 1)*np.minimum(projected-shift, 0.)
        k = np.exp(-.5*(distance**2 + ((p-local["level"])/max(local["radius"], 1e-9))**2))
        if task == "C":
            k *= np.clip(p/18, 0, 1)
        delta = .5*(1-k)*delta + k*shift
    out = p + delta
    # Only the latest release may extend the correction beyond the core.
    latest = head.get("bank", [])[-1] if head.get("bank") else {}
    if task == "C" and "downstream" in latest:
        gap = latest["center"] - signature
        d = np.maximum(abs(gap)/.016 - 1, 0)
        k = np.clip((gap-.004)/.008, 0, 1)*np.exp(-.5*(d*d+((p-latest["level"])/18)**2))
        out += .9*k*np.clip(latest["downstream"]-out, -9, 0)
    return out.clip(0, head["max_rul"])


def describe(stats):
    return [stats[k] for k in ("level", "span", "center", "spread")]
