"""C flight clock with a calibrated ascent/descent response.

Read one flight at a time. Fit transient noise within each training engine
so the response model cannot learn that a particular engine lived longer.
"""
import numpy as np

from evidence import TrainingSplit
import cold_v35
import life_state


def _unit(value):
    return np.clip(value, 0., 1.)


def fit(h, train, groups):
    """Fit wear sensitivity and directional lag from source trajectories."""
    if not isinstance(train, TrainingSplit) or train.get("projected") or len(groups) < 2:
        raise ValueError("initial training trajectories required")
    x, y = train["x"], train["y"]
    if x.shape != (len(y), 257) or "scale" not in h:
        raise ValueError("complete flight responses and operating error model required")
    q = (life_state._flight(h, x)-h["mean"]) @ h["axis"]-h["origin"]
    adjusted = q-cold_v35.project(h, x, None)
    legs = x[:, 85:219].reshape(-1, 2, 67)
    contrast = legs[:, 0]-legs[:, 1]
    gas = contrast[:, 55:]-contrast[:, :55] @ h["condition"]
    slopes, blocks = [], []
    for group in groups:
        span = max(1., float(y[group].max()))
        ids = group[y[group] > .60*span]
        delta = q[ids]-q[ids].mean()
        if len(ids) >= 3 and delta@delta > 1.e-12:
            slopes.append(-(delta @ (y[ids]-y[ids].mean()))/(span*(delta@delta)))
        ids = group[y[group] >= .50*span]
        if len(ids) >= 3:
            blocks.append(ids)
    if not slopes or len(blocks) < 2:
        raise ValueError("insufficient early wear support")
    slope = float(np.clip(np.median(slopes), 1., 12.))
    # Strip each engine's slow trajectory from both the lag response
    # and the error of the inverse wear clock. Use actual cycle distances.
    target = y+slope*h["typical"]*adjusted
    rows = []
    for ids in blocks:
        weight = np.exp(-.5*((y[ids, None]-y[ids])/5.)**2)
        obs = np.column_stack((gas[ids], target[ids]))
        high = obs-(weight@obs)/weight.sum(1, keepdims=True)
        rows.append(high-high.mean(0))
    a = np.vstack(rows)
    sd = a[:, :-1].std(0).clip(1.e-10)
    z = a[:, :-1]/sd
    coef = np.linalg.solve(z.T@z+.05*len(z)*np.eye(z.shape[1]), z.T@a[:, -1])/sd
    # Fold operating compensation and sensor combination into one dot product.
    readout = np.r_[-np.asarray(h["condition"])@coef, coef]
    center = gas[np.concatenate(blocks)].mean(0)@coef
    return dict(slope=slope, readout=readout.tolist(), center=float(center))


def project(h, x, p):
    """Estimate remaining cycles independently of the deployed cold prediction."""
    if x.shape != (len(p), 257) or p.shape != (len(x), 19):
        raise ValueError("expected full flight and scale projection")
    state = h["response38"]
    span = max(h["typical"], 1.)
    legs = (x[:, 85:152]-x[:, 152:219]) @ state["readout"]
    lag = np.clip(legs-state["center"], -3., 3.)
    q, phase, heat = p[:, 1], p[:, 4], p[:, 7]
    trend = np.tanh(4.*p[:, 9])
    slow = _unit(trend)
    hot = _unit((heat-1.)/2.)*_unit(1.-p[:, 9])
    # A thermal displacement can be real even when the population is
    # symmetric. Trust the extra transient terms only when the signed
    # short-life vote also agrees. Otherwise use the lower-variance clock.
    consensus = _unit(-4.*p[:, 9]-3.)
    # A broad range of lifespans makes positive extrapolation uncertain.
    confidence = _unit((.26-h["scatter"]/span)/.125)
    span_ratio = 1.+.18*confidence*slow-.14*_unit(-trend)
    wear = state["slope"]*(q-p[:, 18])
    ordinary = span*(span_ratio-(.75+.15*slow)*wear)+p[:, 17]+(1.-slow)*lag
    # Strong thermal departures make the static wear projection less
    # reliable. Compare short vs long response equilibria to the fleet phase.
    steady = span*phase
    dynamic = .35*(p[:, 16]-steady)-.20*(p[:, 15]-steady)
    warm = span*(.92-.8*state["slope"]*q)+p[:, 17]+lag
    dynamic -= .25*np.maximum(.8*span-steady, 0.)+.1*np.maximum(heat-4., 0.)
    warm += consensus*(2.*p[:, 17]+dynamic)
    # Normalize the two likelihoods before combining the experts. An
    # unsupported ordinary regime must not leak into the warm estimate.
    mass = hot+(1.-hot)*(1.-p[:, 8]**2)
    share = np.divide(hot, mass, out=np.zeros_like(hot), where=mass > 0.)
    estimate = np.clip(ordinary+share*(warm-ordinary), 0., h["max_rul"])
    return np.where(p[:, 6], estimate, p[:, 5])[:, None]


def cold(h, p, base):
    """Fade back to the reference once the long clock resolves wear."""
    if "posterior" in h or "response38" not in h or len(h["profiles"]) < 3:
        return base
    hot = _unit((p[:, 7]-1.)/2.)*_unit(1.-p[:, 9])
    consensus = _unit(-4.*p[:, 9]-3.)
    early = _unit((p[:, 4]-.65+.15*hot)/.10)
    trust = 1.-(1.-hot)*p[:, 8]**2
    # Once wear clearly exceeds source noise, the long clock has a
    # better-conditioned inverse. Short-lived devices reach this sooner.
    noise = max(.001, h["noise"])
    fast = (1.-hot)*(1.-_unit(p[:, 9]))
    weak = _unit(6.-(p[:, 1]-p[:, 18])/noise-3.*fast)
    change = np.clip(p[:, 19]-base, -8., 8.)
    scale = noise*max(h["typical"], 1.)*h["response38"]["slope"]
    material = _unit(abs(change)/scale-.5)
    gain = early*trust*((.5+.3*consensus)*hot+.8*(1.-hot)*weak*material)
    return np.where(p[:, 6], np.clip(base+gain*change, 0., h["max_rul"]), base)
