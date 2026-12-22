"""First-release arrival forecast for C, independent of the carry readout."""
import numpy as np

from evidence import TrainingSplit

SPECS = {"A14": dict(method="joint", carry=True, renew="arrival", renew36=True)}
METRICS = ("rmse", "historic_rmse", "fresh_rmse", "worst_loss")


def _unit(x):
    return np.clip(x, 0., 1.)


def prepare(parent, child, train, spec):
    """Fit a temporary observation model from the first new training labels."""
    if (not isinstance(train, TrainingSplit) or not train.get("projected")
            or spec not in SPECS.values()):
        raise ValueError("projected training release and arrival policy required")
    old = parent.meta["signal_v5"]
    h = child.meta["signal_v5"]
    if h is old or "life" not in h or "posterior" in old:
        raise ValueError("arrival needs a separate first-update candidate")
    h.pop("renewal", None)
    h["renew_method"] = "arrival"
    valid = train["new"] & (train["x"][:, 6] > 0.)
    x, y = train["x"][valid], train["y"][valid]
    if len(y) < 3 or np.ptp(y) <= 0. or y.min() <= 1. or h.get("types"):
        return

    # Estimate the observation interval. Regular gaps in the new release
    # support the empirical rate. For sparse irregular releases shrink it
    # towards two knots of the fleet's normalized wear curve.
    gaps = np.diff(np.sort(y))
    step = max(1., float(gaps.mean()))
    cadence = np.exp(-(gaps.std()/(.22*step))**4)
    reference = max(1., 2.*h["typical"]/(len(h["life"]["phase"])-1))
    trust = .2+.8*cadence
    period = float(trust*step+(1.-trust)*reference)
    lifetime = float(y.max()+period)
    rate = h["kappa"]/lifetime
    noise = max(.001, h["noise"])
    # Profile a device-specific intercept and reserve one standard
    # noise unit spread over the release for downward age uncertainty.
    offset = float((x[:, 1]-np.exp(-rate*y)).mean()/noise-1./len(y))
    bottom = float(y.min())
    lag = np.linspace(1., bottom, min(64, int(bottom)))
    rul = bottom-lag
    mean = np.exp(-rate*rul)/noise+offset
    sd = np.hypot(1., .03*mean)
    # Gamma interval prior for a single unseen flight. There is no
    # prediction cursor and no dependence on preceding query samples.
    time = lag/period
    prior = 2.*np.log(time)-time-np.log(sd)
    # A handful of contiguous flights need not imply a dense next release.
    # On plausible early starts retain a second, population-cadence tail.
    # Both components include the scale normalizer of the gamma density.
    if period < reference and lifetime >= .8*h["typical"]:
        gap = lag/reference
        tail = 2.*np.log(gap)-gap-np.log(sd)
        prior = np.logaddexp(prior, tail+np.log(.15*period/reference))
    h["renewal"] = dict(
        kind="arrival", lifetime=lifetime, rate=float(rate), period=period,
        mean=mean.tolist(), sd=sd.tolist(), prior=prior.tolist(), rul=rul.tolist(),
        offset=offset, width=max(1., float(np.median(x[:, 3]))),
        innovation=float(x[:, 17].mean()) if x.shape[1] > 17 else 0.,
        heat=float(x[:, 7].mean()), heat_sd=max(2., 2.5*float(x[:, 7].std())),
        regime=float(x[:, 2].mean()), radius=max(.5, 3.*float(x[:, 2].std())),
        novelty=float(_unit(x[:, 8].mean()/.15)),
        wear=float(x[:, 1].mean()/noise), spread=max(1., float(x[:, 1].std()/noise)),
        gain=1.)


def forecast(h, p, info):
    """Return the independent posterior mean and cross-regime support."""
    if "events" in info:
        from update_v39 import forecast as event_forecast
        return event_forecast(h, p, info)
    q = p[:, 1]/max(.001, h["noise"])
    z = (q[:, None]-info["mean"])/info["sd"]
    logp = info["prior"]-.5*z**2
    mass = np.exp(logp-logp.max(1, keepdims=True))
    target = (mass*info["rul"]).sum(1)/mass.sum(1)
    if p.shape[1] > 17:
        target += .5*(p[:, 17]-info["innovation"])
    heat = (p[:, 7]-info["heat"])/info["heat_sd"]
    mode = (p[:, 2]-info["regime"])/info["radius"]
    progress = _unit(.5+(q-info["wear"])/info["spread"])
    support = _unit((p[:, 4]-.35)/.20)*np.exp(-.5*(heat**2+mode**2))
    support *= 1.-info["novelty"]*(1.-progress)
    return target.clip(0., h["max_rul"]), np.where(p[:, 6], support, 0.)


def predict(h, p, base):
    info = h.get("renewal")
    if not info or h.get("types") or h.get("regional"):
        return base
    target, weight = forecast(h, p, info)
    radius = p[:, 3].clip(0.)
    transfer = info.get("events", {}).get("transport", 0.)
    if transfer:
        # An inverse wear estimate can be precise around the wrong origin.
        # Let the release-based clock move it within a fraction of a lifetime.
        radius += transfer*np.maximum(.30*info["lifetime"]-radius, 0.)
    current = base+info["gain"]*weight*np.clip(target-base, -radius, radius)
    if "transition49" in info:
        import transition_v49
        return transition_v49.combine(p, info["transition49"], current, target, weight)
    return current


def _metrics(values):
    return {k: float(values[k]) for k in METRICS if k in values}


def limits(anchor, info, *, durable_passed=False):
    """Protect the historical clock, discounting a noisy single fresh row."""
    out = dict(rmse=1.20*anchor["rmse"], worst_loss=1.40*anchor["worst_loss"])
    if "historic_rmse" in anchor:
        # A diffuse cadence increases the uncertainty of the latest
        # interval. Allow an extra 0..4% on the temporary rate readout
        # alone. The durable fit, fresh data and worst group keep vetoes.
        slack = 0.
        if durable_passed and "events" in info:
            slack = .04*(1.-info["regularity"])
        out["historic_rmse"] = (1.04+slack)*anchor["historic_rmse"]
    if "fresh_rmse" in anchor:
        n = max(1, anchor.get("fresh_n", 1))
        out["fresh_rmse"] = anchor["fresh_rmse"]+.8*info["width"]/np.sqrt(n)
    return _metrics(out)


def review(parent, child, train, before, val, original):
    """Screen the durable update first, then a single independent forecast."""
    import drift
    info = child.meta["signal_v5"].pop("renewal", None)
    durable = child.meta["signal_v5"].copy()
    measured, verdict = original(parent, child, train, before, val)
    h = child.meta["signal_v5"]
    audit = dict(reference=_metrics(measured), trials=[])
    verdict.update(renew="arrival", temporary=False, arrival=audit)
    if not verdict["passed"] or not verdict["validation"]:
        audit["reason"] = "clock_rejected"
        # Keep the existing deployed-parent rescue for a validation veto.
        # It uses the same fitted clock, never the arrival estimate.
        if (verdict.get("reason") == "validation" and durable.get("limit")
                and "fresh_rmse" in before and not durable.get("types")):
            import renew_v35
            child.meta["signal_v5"] = durable
            renew_v35.prepare(parent, child, train, renew_v35.SPECS["A9"])
            measured, verdict = renew_v35.review(parent, child, train, before, val, original)
            if verdict.get("recovered") and verdict["passed"] and verdict["validation"]:
                audit["reason"] = "prior_recovery"
            verdict.update(arrival=audit)
        return measured, verdict
    if not info or h.get("types") or h.get("regional"):
        audit["reason"] = "unsupported"
        return measured, verdict

    # These are fixed readouts of ONE training fit, not extra training runs.
    # Evaluate one vector of increments and reuse it at each discrete gain.
    bound = limits(measured, info, durable_passed=True)
    audit.update(limits=bound, lifetime=info["lifetime"], period=info["period"],
                 rate=info["rate"])
    base = drift.corrected(child.meta, val["x"])
    h["renewal"] = info
    increment = predict(h, val["x"], base)-base
    # The relative-wear correction competes with the previous interval
    # forecast at each legal gain. Never sacrifice an accepted reference
    # just because a component failed its own validation check.
    reference = None
    if "progress48" in info:
        reference = {k: v for k, v in info.items() if k != "progress48"}
        audit["interval_trials"] = []
    reference_step = None
    for gain in (1., .875, .75, .625, .5, .375, .25, .125):
        trial = drift.score_projection(h, val, base+gain*increment)
        rejected = [k for k, ceiling in bound.items() if trial[k] > ceiling+1.e-8]
        audit["trials"].append(dict(gain=gain, metrics=_metrics(trial), rejected=rejected))
        if rejected and reference is not None:
            if reference_step is None:
                original_head = dict(h, renewal=reference)
                reference_step = predict(original_head, val["x"], base)-base
            fallback = drift.score_projection(h, val, base+gain*reference_step)
            veto = [k for k, ceiling in bound.items() if fallback[k] > ceiling+1.e-8]
            audit["interval_trials"].append(dict(gain=gain, metrics=_metrics(fallback), rejected=veto))
            if not veto:
                h["renewal"] = info = reference
                audit["interval_retained"] = True
                trial, rejected = fallback, []
        if not rejected:
            info["gain"] = gain
            audit.update(gain=gain, reason="accepted")
            verdict.update(temporary=True, temporary_rmse=trial["rmse"])
            return trial, verdict
    h.pop("renewal")
    audit["reason"] = "readout_rejected"
    return measured, verdict
