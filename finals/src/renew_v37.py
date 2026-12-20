"""Reliability-weighted, first-release C forecast. Leave the durable clock alone."""
import numpy as np

import renew_v36 as previous
from renew_v36 import SPECS, forecast, limits, predict


def _profile(x, y, rate, noise):
    """Bound leverage of unsupported operating modes in the sensor offset."""
    heat = x[:, 7]
    deviation = (heat-np.median(heat))/max(2., float(heat.std()))
    novelty = x[:, 8].clip(0., 1.)
    weights = np.exp(-.5*np.minimum(deviation**2, 9.))/(1.+.5*novelty)
    residual = (x[:, 1]-np.exp(-rate*y))/noise
    # Only weighted sums enter the offset. Keep the unweighted estimate as
    # a fallback if a single operating mode dominates the effective count.
    mass = weights.sum()
    effective = mass**2/(weights@weights)
    trust = np.clip((effective-1.)/2., 0., 1.)
    change = trust*np.clip((weights@residual)/mass-residual.mean(), -1., 1.)
    return float(change), float(effective)


def prepare(parent, child, train, spec):
    """Fit a transient forecast on the new, valid training projections only."""
    previous.prepare(parent, child, train, spec)
    h = child.meta["signal_v5"]
    info = h.get("renewal")
    if not info:
        return
    use = train["new"] & (train["x"][:, 6] > 0.)
    x, y = train["x"][use], train["y"][use]
    change, count = _profile(x, y, info["rate"], max(.001, h["noise"]))
    # Very short consecutive runs can arise by chance in sparse telemetry.
    # Trust a dense cadence only when cumulative wear is already measurable
    # and lifetime is short compared to the fleet. Preserve the long tail.
    dense = bool(np.all(np.diff(np.sort(y)) == 1.) and
                 info["lifetime"] < .8*h["typical"] and info["wear"] > 3.)
    # Separate unexplained changes in regime from genuinely dense sampling.
    # Keep the population likelihood when the timing is ambiguous.
    change *= float(dense)
    info["mean"] = (np.asarray(info["mean"])+change).tolist()
    info["offset"] += change
    # Consecutive releases with several measured endpoints can identify
    # cadence better than wear. Increase sensor uncertainty in this case,
    # retaining the broader prior tail if the next release becomes sparse.
    if dense:
        old = np.asarray(info["sd"])
        sd = old*np.sqrt(1.+min(1., count/len(y)))
        info["prior"] = (info["prior"]+np.log(old/sd)).tolist()
        info["sd"] = sd.tolist()
    # Account for uncertain operating conditions estimated from few flights.
    # Heat and regime still gate each individual query, never the batch.
    dilation = float(np.sqrt(1.+float(dense)/count))
    info["heat_sd"] *= dilation
    info["radius"] *= dilation
    info["sample_support"] = dict(count=len(y), effective=count, dense=dense,
                                  offset_change=change, dilation=dilation)


def review(parent, child, train, before, val, original):
    """Keep the original safety bounds and durable-first acceptance test."""
    info = child.meta["signal_v5"].get("renewal") or {}
    result, verdict = previous.review(parent, child, train, before, val, original)
    if "sample_support" in info:
        verdict["arrival"]["sample_support"] = info["sample_support"]
    return result, verdict
