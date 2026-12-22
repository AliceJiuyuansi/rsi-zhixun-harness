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


def compensate(p, info, target, weight):
    """Use a release-relative gas signature, never query history."""
    delta = p[:, 20:32] - info['origin42']
    discrepancy = delta[:, 0] + .5*(delta[:, 1] - delta[:, -1])
    closeness = _unit(1.5 - np.mean(delta*delta, axis=1)/6.)
    reliability = _unit(2.*p[:, 4])*closeness
    support = weight + (1.-weight)*reliability
    return target-np.clip(.5*discrepancy, -2., 2.), np.where(p[:, 6], support, 0.)


def proposals(p, info, estimate, target):
    """Two timing assumptions, sharing the same four training flights."""
    local = info["window51"]
    observed = p[:, 1]/local["noise"]-.2*p[:, 17]
    dist = (observed[:, None]-local["profile"])/1.2
    odds = local["log_mass"]-.5*dist**2
    top = odds.max(1, keepdims=True)
    prob = np.exp(odds-top)
    span = prob.shape[1]
    clock = prob@np.arange(span-1., -1., -1.)/prob.sum(1)
    delta = p[:, 20:32]-info["origin42"]
    basis = np.asarray(info["projection43"])
    miss = delta-(delta@basis)@basis.T
    distance = np.mean(miss*miss, axis=1)
    wear = observed-local["wear"]
    # A pooled lifetime longer than the measured one indicates that
    # rapid wear may itself account for more of the gas-path distance.
    credit = _unit((info["interval47"]["span"]-info["lifetime"])/info["period"])
    width = 1.+.5*credit
    support = np.where(p[:, 6], _unit(2.-wear/9.)/(1.+(distance/width)**5), 0.)

    # Resolve forward progress before relying on the one-sided clock.
    forward = support*_unit(.5+wear/2.)*(.8*clock+.2*target-estimate)
    # Expected truncation error if the current flight could be as early
    # as the training prefix. Bound the adjustment by one mean interval.
    early = (observed[:, None]-local["earlier"])/1.2
    logw = local["earlier_log"]-.5*early**2
    peak = np.maximum(top, logw.max(1, keepdims=True))
    w = np.exp(logw-peak)
    total = w.sum(1)+np.exp(top[:, 0]-peak[:, 0])*prob.sum(1)
    extra = (w@np.arange(span, span+w.shape[1])-w.sum(1)*clock)/total
    overlap = support*np.clip(extra, 0., info["period"])
    # Blend the two delay hypotheses. Return to the forward clock
    # after two noise units of observed wear.
    blend = forward*_unit(wear/2.)+.5*overlap
    # Avoid adding age credit twice on engines already assigned a
    # longer lifetime than the pooled model. Keep downward corrections.
    return {"forward": forward, "overlap": np.minimum(blend, credit*blend)}


def admit(info, head, val, retained, reference, limits, steps, audit):
    """Reject dominated extensions even when all absolute limits pass."""
    import drift
    local = info["window51"]
    audit["initial_metrics"] = _metrics(reference)
    audit["window_trials"] = []
    for mode, step in steps.items():
        for strength in (1., .75, .5, .25):
            proposed = drift.score_projection(head, val, retained+strength*step)
            failed = [k for k, cap in limits.items() if proposed[k] > cap+1.e-8]
            if not any(proposed[k] < reference[k]-1.e-8 for k in limits):
                failed.append("dominated")
            audit["window_trials"].append(dict(mode=mode, strength=strength, rejected=failed))
            if not failed:
                local.update(gain=strength, mode=mode)
                audit["local_metrics"] = _metrics(proposed)
                return proposed
            if failed == ["dominated"]:
                break
    info.pop("window51")
    return reference


def predict(h, p, base):
    info = h.get("renewal")
    if not info or h.get("types") or h.get("regional"):
        return base
    target, weight = forecast(h, p, info)
    if 'interval47' in info and 'origin42' in info:
        target, weight = compensate(p, info, target, weight)
        target = target.clip(0., h['max_rul'])
    radius = p[:, 3].clip(0.)
    transfer = info.get("events", {}).get("transport", 0.)
    if transfer:
        # An inverse wear estimate can be precise around the wrong origin.
        # Let the release-based clock move it within a fraction of a lifetime.
        radius += transfer*np.maximum(.30*info["lifetime"]-radius, 0.)
    estimate = base+info["gain"]*weight*np.clip(target-base, -radius, radius)
    if info.get("window51", {}).get("gain", 0.) > 0.:
        local = info["window51"]
        return estimate+local["gain"]*proposals(p, info, estimate, target)[local["mode"]]
    return estimate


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
    for gain in (1., .875, .75, .625, .5, .375, .25, .125):
        trial = drift.score_projection(h, val, base+gain*increment)
        rejected = [k for k, ceiling in bound.items() if trial[k] > ceiling+1.e-8]
        audit["trials"].append(dict(gain=gain, metrics=_metrics(trial), rejected=rejected))
        if not rejected:
            info["gain"] = gain
            audit.update(gain=gain, reason="accepted")
            if "window51" in info:
                retained = base+gain*increment
                target, weight = forecast(h, val["x"], info)
                target, _ = compensate(val["x"], info, target, weight)
                steps = proposals(val["x"], info, retained, target.clip(0., h["max_rul"]))
                trial = admit(info, h, val, retained, trial, bound, steps, audit)
            verdict.update(temporary=True, temporary_rmse=trial["rmse"])
            return trial, verdict
    h.pop("renewal")
    audit["reason"] = "readout_rejected"
    return measured, verdict
