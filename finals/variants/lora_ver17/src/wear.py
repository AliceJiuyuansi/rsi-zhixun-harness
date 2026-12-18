"""Single-flight, high-life desaturation for the C fusion model."""
import numpy as np


def plateau(head, gas, thermal_z, reference, signature, cold):
    """Both temperature anomalies use training means and scales.

    A kernel near its flat upper boundary can map flights at substantially
    different wear levels to the same life. Keep the linear gas-temperature
    contrast there and taper it out as the thermal kernel regains resolution.
    """
    from c_inverse import _decode
    active = (reference > 36.) & gas.any(axis=1)
    if not active.any():
        return cold
    support = head["support"]
    beta = _decode(head["inverse_c"]["data"])[0]
    x = gas[active]
    residual = x[:, 28] - x[:, :26] @ beta[:, 2]
    health = (support["mean"][2]-residual)/support["scale"][2]
    health = .8*health - .2*thermal_z[active, 0]
    ref, sig, base = reference[active], signature[active], cold[active]
    divergence = np.clip((sig-.003)/.015, 0., 1.)
    excess = np.clip((ref-base-1.)/4., 0., 1.)
    saturation = np.clip((ref-72.)/6., 0., 1.)*np.clip((.02-sig)/.015, 0., 1.)
    # Bounded calibration selected on leave-engine-out training replays.
    life = 61. + 110.*(health-.70) - 16.*np.maximum(excess, saturation) - 6.*divergence
    weight = np.clip((ref-36.)/12., 0., 1.)*(1.-.25*divergence)
    result = cold.copy()
    result[active] += weight*np.clip(life-base, -18., 18.)
    return result.clip(0., head["max_rul"])


def window(head, train, stats, strength):
    """Fit a local residual and a one-cohort horizon on released training rows."""
    from evidence import TrainingSplit
    if not isinstance(train, TrainingSplit):
        raise ValueError("training split required")
    mask = train["new"]
    y = train["y"][mask]
    cold = train["x"][mask, 2]
    n = len(y)
    # Range correction for n draws within a finite interval. Consecutive
    # accepted medians are used only when consistent with this interval.
    span = float(np.ptp(y)*(n+1)/(n-1))
    if not 1. <= span <= .35*head["max_rul"]:
        return False
    median = stats["median"]
    previous = head.get("recent_life")
    if previous is not None and .5*span < previous-median < 1.8*span:
        span = .65*(previous-median)+.35*span
    residual = float(np.median(y-cold))
    local = dict(method="envelope", mode="window", center=stats["center"], level=stats["level"],
                 median=median, span=span, forecast=max(0., median-span),
                 signed=float(np.clip(residual*strength, -14., 10.)), gain=1.)
    head["recent_life"] = median
    head["bank"] = (head.get("bank", []) + [local])[-4:]
    head["train"] = train["sha256"]
    return True


def adjust(projection, parent, local):
    """Use a moving life prior near the cohort, keep the parent outside."""
    p, signature, cold = projection.T
    center = local["center"]
    level = local["level"]
    clip = lambda x: np.clip(x, 0., 1.)
    if center > .006:
        # Divergence can reverse near failure. Limit upward spillover.
        region = clip(2.-abs(p-level)/21.)*clip((center+.018-signature)/.02)
        region *= clip((level-p)/10.)
        tail = clip((24.-p)/15.)*clip((33.-level)/10.)*clip((.04-signature)/.02)
        region = np.maximum(region, tail)
    else:
        region = clip(2.-abs(signature-center)/.023)*clip(2.-abs(p-level)/24.)
        region *= 1.-clip((signature+.002)/.009)*clip((.012-center)/.012)
    prior = cold+local["signed"]
    target = local["forecast"]
    near = clip(2.-abs(prior-target)/(local["span"]+3.))
    posterior = prior+.55*clip((p-26.)/18.)*near*(target-prior)
    return parent+region*clip(p/10.)*local["gain"]*np.clip(posterior-parent, -20., 15.)
