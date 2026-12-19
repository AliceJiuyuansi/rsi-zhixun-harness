"""Task C readouts using the immutable starter MLP, fleet prior and fitted clock."""
import numpy as np
import thermal


def cold(h, p, novelty, vote, heat, typed):
    # Preserve a positive long-life vote near the healthy end. The pooled
    # action still shrinks uncertain estimates toward the population.
    pooled = h["spec"]["risk"] == "pooled"
    early = np.clip((p[:, 4]-.45)/.35, 0., 1.)
    if pooled:
        typed += .5*(1.-novelty)*(1.-early*np.maximum(vote, 0.))*(p[:, 0]-typed)

    # Correct only the high-side tail. Require a separate thermal warning
    # as well as novel operating modes and poorly resolved wear.
    snr = np.maximum(0., p[:, 1])/max(h["noise"], .001)
    weak = np.exp(-.5*(snr/1.5)**2)
    hot = np.clip((heat-2.)/4., 0., 1.)
    spread = max(h["scatter"], 1.)
    gap = typed-p[:, 5]
    weight = (.5 if pooled else .25)*weak*novelty*hot
    weight *= np.clip(gap/spread-1., 0., 1.)*np.clip(3.-snr, 0., 1.)
    # Under familiar conditions the MLP's absolute output is biased low for
    # healthy engines. Only transfer its deviation from the training reference.
    relative = np.clip(p[:, 5]-h["healthy_mlp"], -spread, spread)
    adjustment = .35*weak*early*(1.-novelty)*relative
    return np.clip(typed+adjustment-weight*np.clip(gap, 0., 2.*spread), 0., h["max_rul"])


def localize(h, c, x):
    """Return a fixed regional readout of the fitted candidate, or None."""
    q = x[:, 1]
    sigma = max(h["noise"], .001)
    if len(q) < 3 or q.mean() < 10.*sigma or h.get("types") or c.get("types"):
        return None
    # Freeze only the sufficient parameters for the preceding prediction.
    # A new batch must not pull low-wear forecasts toward its new rate.
    if h.get("regional"):
        # The existing mask already protects its original reference. Do
        # not stack regions or replace that reference by an unmasked fit.
        return None
    keys = ("regime", "squares", "posterior", "limit", "limit_only", "max_rul")
    prior = {k: h[k] for k in keys if k in h}
    floor = max(8.*sigma, q.min())
    width = max(4.*sigma, .5*np.ptp(q))
    return dict(c, regional=[prior, float(floor), float(width)], limit=None)


def mature(h, p):
    base = thermal.predict(h, p)
    if not h.get("regional") or h.get("types"):
        return base
    prior, floor, width = h["regional"]
    start = dict(prior, kappa=h["kappa"], rates=h["rates"], noise=h["noise"], typical=h["typical"])
    parent = predict(start, p)
    strength = np.clip((p[:, 1]-floor)/width, 0., 1.)
    return parent+h.get("regional_gain", 1.)*strength*(base-parent)


def fit_limit(h, x, y):
    noise = max(h["noise"], .001)
    q = x[:, 1]/noise
    if (len(y) < 3 or h.get("types") or h.get("regional") or q.mean() >= 8.
            or not 0. < np.ptp(y) <= .35*h["typical"]):
        return None
    return [float(v) for v in (y.min(), np.ptp(y), q.mean(), q.std(), x[:, 2].mean(),
                               x[:, 2].std(), x[:, 7].mean(), x[:, 7].std(), np.median(x[:, 10]-y))]


def limit(h, p, base):
    if not h.get("limit") or h.get("types"):
        return base
    low, span, q0, width, reg, sd, heat, hv, bias = h["limit"]
    q = p[:, 1]/max(h["noise"], .001)
    # Condition on the new flight having progressed past the fit sample.
    # Reliability decreases on another gas path or in a healthier regime.
    advance = np.clip((q-q0)/max(width, 1.)+.25*np.clip(q0/3., 0., 1.), 0., 1.)
    # If the newly observed residuals independently point to overestimation,
    # allow a modest correction within one noise band of the last reading.
    support = np.exp(-.5*np.minimum(q-q0, 0.)**2)
    overlap = np.clip(heat/6., 0., 1.)*np.clip(p[:, 7]/6., 0., 1.)
    advance = np.maximum(advance, support*np.clip(overlap+.5*bias/max(span, 1.), 0., 1.))
    same = np.exp(-.5*((p[:, 2]-reg)/max(2.*sd, 1.5))**2-.5*((p[:, 7]-heat)/max(2.*hv, 2.))**2)
    knee = np.exp(-.5*h["kappa"])/max(h["noise"], .001)
    weak = np.clip(1.-q/max(1., knee), 0., 1.)
    scale = np.minimum(p[:, 3], max(span, .05*h["typical"]))
    over = np.clip(base-low+.75*scale, 0., scale)
    return np.where(p[:, 6], np.maximum(0., base-advance*same*weak*over), p[:, 5])


def predict(h, p):
    if "posterior" not in h or h.get("limit_only"):
        base = np.where(p[:, 6], p[:, 10], p[:, 5])
    else:
        base = mature(h, p)
    return limit(h, p, base)
