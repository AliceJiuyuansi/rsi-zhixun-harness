"""Classify thermal signatures and isolate independent clocks in mixed releases."""
import numpy as np

import life_state as core


def fit_type(h, z):
    q = z @ h["axis"]-h["origin"]
    phi = np.column_stack((q, q*q, np.ones(len(q))))
    coeff = np.linalg.lstsq(phi, z[:, 4], rcond=None)[0]
    residual = z[:, 4]-phi @ coeff
    sigma = max(1.e-8, float(np.median(np.abs(residual-np.median(residual)))/.6745))
    return dict(temperature=coeff.tolist(), sigma=sigma)


def score(h, z, q):
    a, b, c = h["thermal"]["temperature"]
    return (z[:, 4]-(a+b*q)*q-c)/h["thermal"]["sigma"]


def groups(p):
    # Regularize the inferred amplitude when the response is near a crossing.
    strength = 1.-p[:, 1]/.4
    return p[:, 7]*strength/(strength**2+.3**2) > 2.


def updates(h, p, y, method):
    total = core._posterior(h, p, y, method)
    sides = groups(p)
    err = y-.5*p[:, 4]*h["typical"]
    # Require independent evidence from both corrected labels and sensors.
    split = (min(sum(sides), sum(~sides)) >= 2
             and abs(np.mean(p[sides, 7])-np.mean(p[~sides, 7])) > 2.
             and np.mean(err[~sides])-np.mean(err[sides]) > max(.16*h["typical"], .75*h["scatter"]))
    if h.get("types") or split:
        clocks = {}
        for side in (False, True):
            u = sides == side
            prior = h.get("types", {}).get(str(side), {})
            if not u.any():
                clocks[str(side)] = prior
                continue
            state = dict(h, **prior)
            if not prior:
                # Never initialize a new clock with pooled sufficient statistics.
                for key in ("moments", "seen", "regime", "squares", "lower", "posterior"):
                    state.pop(key, None)
            clocks[str(side)] = core._posterior(state, p[u], y[u], method)
        total["types"] = clocks
    return total


def predict(h, p):
    if not h.get("types"):
        return core.predict(h, p[:, :7])
    flags = groups(p)
    out = np.empty(len(p))
    for key in (False, True):
        mask = flags == key
        if mask.any():
            out[mask] = core.predict(dict(h, **h["types"][str(key)]), p[mask, :7])
    return out
