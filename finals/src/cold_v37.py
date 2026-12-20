"""Single-flight expert selection on the existing projected sensor columns."""
import numpy as np


def _unit(x):
    return np.clip(x, 0., 1.)


def predict(h, p, reference):
    """Select a readout, never update the population clock from a query."""
    if "posterior" in h or len(h["profiles"]) < 3:
        return reference
    scale = max(1., h["typical"])
    q, phase, heat, novelty, skew = (p[:, i] for i in (1, 4, 7, 8, 9))

    # Common conditions, evidence against a short trajectory. Shrink the
    # long-life premium when the source horizons disagree. Attenuate the
    # noisy inverse slope under weak wear, after the operating correction.
    premium = .16*_unit((.26-h["scatter"]/scale)/.125)
    age = .8*h["independent"]["slope"]*(q-p[:, 20])
    slow = scale*(1.+premium-age)+.6*p[:, 17]

    # Guard against short horizons when the early inverse is unstable.
    # Combine independent and smoothed clocks only in a coherent fleet.
    ratio = h["scatter"]/scale
    confidence = .45+.45*_unit((.20-ratio)/.07)
    slow = reference+confidence*(slow-reference)
    slow += .6*_unit((.17-ratio)/.04)*(p[:, 18]-slow)
    slow_gate = _unit(2.*(skew+.85))*_unit((phase-.74)/.10)
    ordinary = .75*_unit((.19-ratio)/.06)*slow_gate*(slow-reference)
    # Under a short-life vote and ordinary temperatures, do not interpret
    # noise around zero wear as mature degradation. Use the population
    # short horizon and the measured pressure innovation, only near onset.
    short = scale*(.855-1.25*h["independent"]["slope"]*(q-p[:, 20]))+2.*p[:, 17]
    bound = max(1., h["scatter"])
    short_gate = _unit(-skew)*_unit((phase-.80)/.12)
    ordinary += .35*short_gate*np.clip(short-reference, -bound, bound)

    # A short-life vote must agree with the heat measurement to activate
    # the rapid-response filter.
    heat_gate = _unit((heat-1.)/2.)
    rapid = .30*(p[:, 18]-reference)+.20*(p[:, 16]-reference)
    accelerated = _unit(-skew)*_unit((phase-.68)/.12)*rapid

    # Extreme operating shifts and later flights bypass these specialists.
    support = _unit(1.-2.*novelty)
    delta = _unit(1.-heat)*ordinary+heat_gate*accelerated
    adjusted = reference+support*np.clip(delta, -bound, bound)
    return np.where(p[:, 6], adjusted.clip(0., h["max_rul"]), reference)
