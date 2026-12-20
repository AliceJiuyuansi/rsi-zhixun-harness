"""Condition-corrected observables for the device state model."""
from itertools import combinations_with_replacement
import numpy as np


def observe(raw, stats=None, counts=None):
    import sysid_v30
    s = np.asarray(raw, dtype=float)
    if s.shape != (512, 18) or not np.isfinite(s).all():
        raise ValueError("invalid C flight")
    _, mach, angle, t, t24, t30, t48, t50, _, p, _, p24, ps30, p30, p50, fan, core, fuel = s.T
    if (np.any(s[:, 3:] <= 0.) or np.any(p24 <= p) or np.any(p30 <= p24)
            or np.any(t24 <= t) or np.any(t30 <= t24)):
        # An invalid gas path cannot update the clock. Use the incoming
        # CPU network for this flight, with a separate validity indicator.
        return np.zeros(202 + sysid_v30.WIDTH)
    theta = np.sqrt(t/518.67)
    inputs = [(fan/theta-2050.)/300., (mach-.58)/.12, (t-480.)/24.,
              np.log(p/8.), (angle-65.)/15.]
    terms = list(inputs)
    for i, j in combinations_with_replacement(range(5), 2):
        terms.append(inputs[i]*inputs[j])
    for i, j, k in combinations_with_replacement(range(5), 3):
        terms.append(inputs[i]*inputs[j]*inputs[k])
    design = np.column_stack(terms)
    low = np.log(t24/t)/np.log(p24/p)
    high = np.log(t30/t24)/np.log(p30/p24)
    response = np.log(np.column_stack((core/theta/8000., t24/t, t30/t24, t48/t30,
                                        t50/t48, p24/p, p30/p24, p50/p, fuel*theta/p,
                                        low, high, ps30/p30)))
    x, y = design.mean(0), response.mean(0)
    import health_v29
    legs = health_v29.observe(s, design, response)
    if stats is not None:
        # Keep the uncentered matrices for the single-flight intercept.
        dx, dy = design-x, response-y
        for name, value in (("xx", dx.T @ dx), ("xy", dx.T @ dy)):
            if name in stats:
                stats[name] += value
            else:
                stats[name] = value
    return np.r_[x, y, legs, sysid_v30.observe(s, counts, design, response), 1.]
