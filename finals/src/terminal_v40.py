"""C terminal log wear. Accumulate two weighted lines, gate the readout."""
import numpy as np


def _unit(x):
    return np.clip(x, 0., 1.)


def accumulate(h, p, y):
    """Two normal equations on newly released training flights, no history scan."""
    if "response38" not in h or "life" not in h or h.get("types"):
        return
    q = p[:, 1].clip(.02)
    z = np.log(q)
    # Constant noise on damage implies inverse log-variance proportional
    # to q squared. The extra q gives recent high-wear flights leverage.
    sq = q*q
    w = np.vstack((sq, sq*q))
    raw = np.column_stack((w.sum(1), -w@y, w@(y*y), w@z, -w@(y*z)))
    prev = h.get("end_stats", {})
    h["end_stats"] = dict(eq=(raw+prev.get("eq", 0.)).tolist(),
                          peak=max(float(q.max()), prev.get("peak", 0.)),
                          heat=float(p[np.argsort(y)[:4], 7].mean()))


def parameters(h):
    s = h.get("end_stats")
    if (not s or "response38" not in h or "posterior" not in h or h.get("limit_only") or h.get("types")
            or h.get("seen", 0) < 4):
        return None
    n = max(.001, h["noise"])
    if s["peak"] <= 12.*n:
        return None
    aa, ab, bb, u, v = np.asarray(s["eq"]).T
    anchor = h["kappa"]/max(1., h["clock"], h.get("lower", 0.))
    prior = (n/.03)**2
    reg = (n/(.05*anchor))**2
    aa = aa+prior
    bb = bb+reg
    u = u+prior*h["life"]["end"]
    v = v+reg*anchor
    det = aa*bb-ab*ab
    shift = (u*bb-v*ab)/det
    rate = np.clip((aa*v-ab*u)/det, .65*anchor, 1.5*anchor)
    heat = float(_unit((s["heat"]-1.)/3.))
    strength = float(_unit((s["peak"]/n-12.)/15.))
    return dict(rate=rate.tolist(), shift=shift.tolist(), heat=heat, n=n, gain=strength)


def apply(info, p, base):
    q = p[:, 1]
    n = info["n"]
    if len(q) == 1 and q[0] <= 20.*n:
        return base
    z = np.log(q.clip(.01))
    b, r = info["shift"], info["rate"]
    hot = info["heat"]
    est = hot*np.maximum((b[0]-z)/r[0], 0.)+(1.-hot)*np.maximum((b[1]-z)/r[1], 0.)
    # d(log wear)/dRUL = -rate. Differences well inside one
    # measurement standard deviation should not replace the old readout.
    confidence = _unit(np.abs(est-base)*(hot*r[0]+(1.-hot)*r[1])*q/n)
    strength = info["gain"]*_unit((q/n-20.)/15.)*confidence**2
    return np.where(p[:, 6], base+strength*np.clip(est-base, -3., 3.), base)


def select(child, val, measured, verdict, before):
    """Do not change the permanent decision. Validate only bounded readouts."""
    import drift
    if not (verdict["passed"] and verdict["validation"] and val.get("projected") and "x" in val):
        return measured, verdict
    h = child.meta["signal_v5"]
    info = parameters(h)
    if not info:
        return measured, verdict
    base = drift.corrected(child.meta, val["x"])
    delta = apply(info, val["x"], base)-base
    for gain in (1., .5, .25, .125):
        trial = drift.score_projection(h, val, base+gain*delta)
        safe = all(trial[t] <= multiplier*measured[t]+1.e-8
                   for t, multiplier in (("rmse", 1.04), ("historic_rmse", 1.04),
                                         ("worst_loss", 1.10)) if t in measured)
        if verdict.get("recovered"):
            safe = safe and all(trial[t] <= multiplier*before[t]+1.e-8
                                for t, multiplier in (("rmse", 1.20), ("historic_rmse", 1.20),
                                                      ("worst_loss", 1.40)) if t in before)
        if safe and trial.get("fresh_rmse", 0.) <= measured.get("fresh_rmse", 0.)+.5:
            info["gain"] *= gain
            h["terminal"] = info
            verdict["terminal"] = dict(gain=info["gain"], prior=measured["rmse"], deployed=trial["rmse"])
            return trial, verdict
    verdict["terminal"] = dict(gain=0.)
    return measured, verdict
