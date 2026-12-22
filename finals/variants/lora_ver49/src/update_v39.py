"""Finite-cycle wear forecast for the first batch of fresh C training labels."""
import numpy as np

import rate_v38 as previous
import renew_v36 as arrival
from rate_v38 import SPECS, predict


def _unit(x):
    return np.clip(x, 0., 1.)


def _interval(span, draws, width):
    """Lag PMF of a random observation in a block sampled without replacement.

    The number of earlier observations, given a selected cycle, is
    hypergeometric. Accumulate its first 'width' probabilities by recurrence.
    Each observation in that block is equally likely. No query counter.
    """
    d = np.arange(1., span)
    term = np.r_[1., np.cumprod(np.maximum(span-draws+1.-d, 0.)/(span-d))]
    density = term.copy()
    for j in range(1, min(draws, width)):
        term = np.r_[0., term[:-1]*(draws-j)*d/((span-d)*j)]
        density += term
    return density/density.sum()


def fingerprint(h, z, groups):
    """Separate common wear from source-specific departures of the gas path.

    Fit the covariance on healthy training flights, centered separately
    within each source. Keep all twelve responses to retain novel modes.
    """
    q = z @ h["axis"]-h["origin"]
    phi = np.column_stack((q, q*q, np.ones_like(q)))
    slope = np.linalg.lstsq(phi, z, rcond=None)[0]
    residual = z-phi@slope
    blocks = [residual[g[:len(g)//2]] for g in groups]
    within = np.concatenate([b-b.mean(0) for b in blocks])
    cov = within.T@within/len(within)
    root = np.linalg.cholesky(cov+np.diag(np.maximum(.001*cov.diagonal(), 1.e-13)))
    return dict(slope=slope.tolist(), white=np.linalg.solve(root, np.eye(12)).T.tolist())


def signature(h, z, q):
    state = h["fingerprint"]
    phi = np.column_stack((q, q*q, np.ones_like(q)))
    return (z-phi@state["slope"])@state["white"]


def prepare(parent, child, train, spec):
    """Project a regular/irregular sampling law and fit a single wear offset."""
    if spec not in SPECS.values():
        raise ValueError("rate policy required")
    arrival.prepare(parent, child, train, arrival.SPECS["A14"])
    h = child.meta["signal_v5"]
    h["renew_method"] = "rate"
    info = h.get("renewal")
    if not info:
        return
    valid = train["new"] & (train["x"][:, 6] > 0.)
    x, y = train["x"][valid], train["y"][valid]
    bottom = float(y.min())
    if bottom > 128 or np.any(y != np.floor(y)) or np.unique(y).size != len(y):
        # The discrete sampling prior is inappropriate for fractional,
        # very long or mixed trajectories. Preserve the continuous model.
        return previous.prepare(parent, child, train, spec)

    gaps = np.diff(np.sort(y))
    stride = float(gaps.mean())
    regular = float(np.exp(-(gaps.std()/(.22*stride))**4))
    # Nominal observation density comes from the fleet's wear phase grid.
    # Keep spacing uncertainty even after consecutive flights.
    count = int(bottom)
    draws = min(count, max(1, (len(h["life"]["phase"])-1)//2-len(y)))
    period = float(regular*stride+(1.-regular)*bottom/draws)
    width = len(y)+1
    lag = np.arange(1., count+1)
    random = _interval(count, draws, width)
    positions = stride*np.arange(1., min(count, width)+1)
    fixed = np.exp(-.5*((lag-positions[:, None])/(.35*stride))**2).sum(0)
    # Early in life even a run of adjacent flights may be a sparse sample.
    # Raise confidence in the observed pace when wear is already resolved.
    resolved = _unit((info["wear"]-3.)/2.)*_unit((.85-y.max()/h["typical"])/.15)
    trust = regular*(.6+.35*resolved)
    interval = (1.-trust)*random+trust*fixed/fixed.sum()

    noise = max(.001, h["noise"])
    # With sparse releases the first labelled flight can already be
    # separated from the start by an unlabelled interval. A long-life
    # device vote adds half of the excess spacing over one cycle.
    vote = float(x[:, 9].mean())
    slow, fast = _unit(vote), _unit(-vote)
    hot = _unit((info["heat"]-1.)/2.)
    lifetime = float(y.max()+period+.5*slow*(1.-regular)*max(0., period-1.))
    rate = h["kappa"]/lifetime
    curve = np.asarray(h["life"]["curve"]).mean(0)

    def profile(rul):
        # Learn non-exponential early wear from pooled training trajectories.
        normal = np.interp(rul/lifetime, h["life"]["phase"], curve)
        return .5*(normal+np.exp(-rate*rul))/noise

    # Treat pressure as a correlated measurement of wear, not a second
    # independent source of lifetime evidence. Apply to both fit and query.
    pressure = float(.2+.15*hot)
    offset = float((x[:, 1]/noise-pressure*x[:, 17]-profile(y)).mean())
    rul = bottom-lag
    mean = profile(rul)+offset
    # Faster wear resolves successive flights more clearly while the
    # pressure channel is reliable under a small operating shift.
    sd = np.hypot(1.+.4*regular-.2*fast*(1.-.5*hot), .05*mean)
    prior = np.log(interval.clip(1.e-24))-np.log(sd)
    # A short run of adjacent flights is possible under either cadence.
    # Keep a sparse alternative for signals well beyond the next block.
    if trust > 0. and stride < 2. and bottom > width:
        sparse = dict(prior=(np.log(random.clip(1.e-24))-np.log(sd)).tolist(),
                      mean=float(mean[width-1]), sd=float(sd[width-1]))
    else:
        sparse = None
    # A low wear reading inflates the cold estimate but reduces the fitted
    # offset. Correct this sign reversal within one sensor-resolution band.
    import device_state
    # A launch correction improves the initial prediction but is not
    # evidence of an error in the wear phase. Do not feed it back.
    err = device_state.predict(parent.meta["signal_v5"], x, phase_reference=True)-y
    center = .5*(np.median(err)+err.mean())
    limit = max(1., 6.*noise*h["typical"])
    shift = float((.6+.2*(1.-info["novelty"]))*(1.-regular)*np.clip(center, -limit, limit))
    # A displaced temperature channel can reverse a cold residual.
    # Rely on the measured change in wear rather than its absolute level.
    displaced = _unit(x[:, 8].mean())*(1.-hot+hot*_unit(-offset/3.))
    shift *= float(1.-displaced)
    if "fingerprint" in h:
        # Only movement across the rows of this release can distinguish
        # route drift from a stable identifier. Reduce the distance penalty
        # along directions where this engine already moved substantially.
        sig = x[:, 20:32]
        origin = sig.mean(0)
        centered = sig-origin
        info["origin42"] = origin.tolist()
        # A cold intercept outside the resolution band is unreliable on
        # displaced sensors. Keep the measured relative clock instead.
        mismatch = float(_unit((abs(center)-2.)/limit)*_unit(x[:, 8].mean()*2.))
        info["mismatch43"] = mismatch
        # Discount the unresolved first interval if labels reveal an
        # overestimate. A weak fleet vote alone need not imply long life.
        info["coverage43"] = float(1.-_unit(center/limit)*_unit(x[:, 8].mean()*2.))
        shift *= 1.-mismatch
        # A weak fleet vote makes that same vote an unreliable marker of
        # device identity. Prefer the geometry of this batch on new routes.
        info["weak44"] = float(_unit((.95-abs(vote))/.30)*_unit(2.*x[:, 8].mean()))
        if info["weak44"] > 0. and x.shape[1] >= 35:
            info["thermal44"] = float(np.mean(x[:, 33]-x[:, 7]))
            # This posterior contains only flights later than the first
            # release. Learn which direction in the two wear channels and
            # pressure corresponds to *later* on this specific engine.
            tracks = x[:, [1, 32, 17]]
            pivot = tracks.mean(0)
            trend_sd = tracks.std(0)+1.e-6
            age = (y.mean()-y)/max(1.e-8, float(y.std()))
            evidence = age@((tracks-pivot)/trend_sd)/len(y)
            weights = evidence/(1.+evidence@evidence)
            info["trend45"] = [pivot.tolist(), trend_sd.tolist(), weights.tolist()]
            # With several pooled releases the next observation block no
            # longer has the same width. Large heat shifts also confound
            # pressure with wear. Keep the original readout in either case.
            if len(y) <= 4 and hot < .5 and np.ptp(tracks[:, 0]) > 1.e-8:
                # Cadence and wear are weakly identified by a short release.
                # Keep a second, sensor-independent prediction at the middle
                # of the next arrival block. Never use a validation label.
                info["cadence46"] = float(max(0., bottom-.5*(width+1)*period))
                # When steady and transient sensors agree on the wear
                # scale, pool the early inverse time constant with that
                # of the fleet. Allow for one uncertain initial interval.
                if np.mean(np.abs(x[:, 1]/noise-x[:, 32])) <= 3.:
                    pooled = .5*(lifetime+h["typical"])+period
                    decay = h["kappa"]/pooled
                    observed = x[:, 1]/noise-.2*x[:, 17]
                    intercept = (observed-np.exp(-decay*y)/noise).mean()
                    # The old measurement mixes an absolute age shift
                    # with a change in wear. Use raw order statistics
                    # for this separate conditional readout.
                    info["interval47"] = dict(
                        expected=(np.exp(-decay*rul)/noise+intercept).tolist(),
                        log_mass=np.log(interval.clip(1.e-24)).tolist(),
                        span=float(pooled))
                    # Require local wear progress before trusting a forward-only
                    # age distribution. Pressure affects both anchors and queries.
                    if hot == 0. and np.ptp(observed) > 1.e-8:
                        info["progress48"] = dict(
                            origin=float(observed.mean()),
                            scatter=float(max(1., observed.std())))
        if mismatch > 0. or info["weak44"] > 0.:
            # Woodbury form with one column per fresh observation.
            gram = centered@centered.T + .5*len(sig)*np.eye(len(sig))
            root = np.linalg.solve(np.linalg.cholesky(gram), centered)
            info["projection43"] = root.T.tolist()
            info["effective43"] = float(centered.shape[1]-np.sum(root*root))
    # Propagate uncertainty about the age of the first labelled flight.
    rate_sd = float(rate*period/lifetime)
    info.update(kind="rate", events=dict(draws=draws, pressure=pressure,
                                         regular_mass=float(trust), vote=vote,
                                         conditional=True, sparse=sparse,
                                         transport=float(_unit(x[:, 8].mean())),
                                         scale=float(x[:, 18].mean()/noise) if x.shape[1] > 18 else 0.,
                                         novelty=float(x[:, 8].mean()),
                                         lag=float((x[:, 16]-x[:, 15]).mean())),
                phase_shift=shift, period=period, rate=rate, rate_sd=rate_sd,
                regularity=regular, lifetime=lifetime, offset=offset,
                prior=prior.tolist(), mean=mean.tolist(), sd=sd.tolist(),
                rul=np.clip(rul+shift, 0., bottom-.5).tolist())


def reconcile(h, p, info):
    """Temper a short-life forecast using independent changes since release.

    A fleet vote and response lag can share a persistent device offset.
    Subtract their values on the fitted training block before blending.
    """
    event = info["events"]
    short = _unit((h["typical"]-info["lifetime"])/info["period"])
    trust = info["weak44"]*short*(1.-info["regularity"])*(1.-_unit((info["heat"]-1.)/2.))
    if not trust:
        return np.zeros(len(p))
    pivot = info["trend45"][0]
    noise = max(.001, h["noise"])
    wear = p[:, 1]/noise-pivot[0]/noise
    dynamic = p[:, 32]-pivot[1]
    lag = p[:, 16]-p[:, 15]-event["lag"]
    change = 1.5*(p[:, 9]-event["vote"])+.06*lag+wear-dynamic
    return trust*np.clip(change, -2., 2.)


def forecast(h, p, info):
    """One independent prediction per flight, used for audit and deployment."""
    q = p[:, 1]/max(.001, h["noise"])
    signal = q-info["events"]["pressure"]*p[:, 17]
    event = info["events"]
    if event.get("conditional"):
        # Condition the measurement likelihood before integrating lag.
        # Only relative innovations are identified by a single release.
        scale_delta = (p[:, 18]/max(.001, h["noise"])-event["scale"]
                       if p.shape[1] > 18 else 0.)
        prior_delta = 2.*(p[:, 9]-event["vote"])-.1*scale_delta
        hot = _unit((info["heat"]-1.)/2.)
        signal += np.clip(_unit(event["vote"])*prior_delta+
                          .2*hot*(p[:, 8]-event["novelty"]), -1., 1.)
    z = (signal[:, None]-info["mean"])/info["sd"]
    odds = info["prior"]-.5*z*z
    mass = np.exp(odds-odds.max(1, keepdims=True))
    target = (mass*info["rul"]).sum(1)/mass.sum(1)
    sparse = event.get("sparse")
    if sparse:
        surprise = (signal-sparse["mean"])/sparse["sd"]
        odds = sparse["prior"]-.5*z*z
        mass = np.exp(odds-odds.max(1, keepdims=True))
        alternative = (mass*info["rul"]).sum(1)/mass.sum(1)
        target += .5*_unit(surprise-1.5)*(alternative-target)
    # A long-life vote and disagreement between the two response curves
    # measure the same aging process. Recenter their joint innovation on
    # this release, limiting the adjustment to two cycles in either direction.
    slow = _unit(2.*event["vote"])
    change = 10.*(event["vote"]-p[:, 9])+.1*(event["lag"]-p[:, 16]+p[:, 15])
    fleet_shift = np.clip(slow*change, -2., 2.)
    target += fleet_shift
    # Compare operating shifts within this device, not with the source mean.
    long = _unit(event["vote"])
    short = _unit(-event["vote"])
    scale = p[:, 18]/max(.001, h["noise"]) if p.shape[1] > 18 else 0.
    drift = np.clip(scale-event["scale"], -1., 1.)
    novelty = p[:, 8]-event["novelty"]
    target += long*drift - short*(1.-info["regularity"])*(.75 + 2.*novelty)*(1.-_unit(4.*event["novelty"]))
    # Under weak agreement, allow for the unresolved interval preceding
    # the earliest labelled observation. Keep regular sampling unchanged.
    reserve = _unit((.95-abs(event["vote"]))/.35)*(1.-info["regularity"])
    target += reserve*min(2., .5*info["period"])*info.get("coverage43", 1.)
    heat = (p[:, 7]-info["heat"])/info["heat_sd"]
    mode = (p[:, 2]-info["regime"])/info["radius"]
    progress = _unit(.5+(q-info["wear"])/info["spread"])
    support = _unit((p[:, 4]-.35)/.2)*np.exp(-.375*(heat**2+mode**2))
    support *= 1.-info["novelty"]*(1.-progress)
    transfer = event.get("transport", 0.)
    if transfer:
        # On a displaced sensor baseline, use the change in wear since
        # the release. Suppress backward readings and incompatible routes.
        advance = _unit(.75+.5*(q-info["wear"]))
        compatible = np.exp(-.375*(heat**2+mode**2)-(event["vote"]-p[:, 9])**2)
        local = _unit((p[:, 4]-.25)/.25)*advance*compatible
        support += transfer*(local-support)
        if "origin42" in info:
            # The same thermal score can occur on unrelated equipment.
            # Gate the temporary update by the full whitened innovation.
            delta = p[:, 20:32]-info["origin42"]
            distance2 = np.mean(delta*delta, axis=1)
            compatible = 1./(1.+(distance2/5.)**3)
            revised = _unit((p[:, 4]-.25)/.25)*(1.-transfer*(1.-advance))
            revised = (.75*support+.25*compatible*revised)*np.sqrt(compatible)
            support += transfer**2*(revised-support)
            weak = info.get("weak44", 0.)
            if info.get("mismatch43", 0.) > 0. or weak > 0.:
                # On unfamiliar routes test the full signature against
                # this device's covariance and evidence of forward wear.
                movement = delta@info["projection43"]
                residual = np.sum(delta*delta, axis=1)-np.sum(movement*movement, axis=1)
                dist = np.maximum(0., residual)/max(info["effective43"], 1.e-8)
                affinity = 1./(1.+(dist/3.)**3)
                local = _unit((p[:, 4]-.12)/.2)*affinity*_unit(1.+(q-info["wear"])/1.5)
                support += info["mismatch43"]*(local-support)
                if weak:
                    # The vote can flip inside the same lifetime. Use
                    # thermal and operating changes as separate checks.
                    metric = dist+.5*(heat**2+mode**2)
                    confidence = _unit((p[:, 4]-.25)/.25)
                    match = confidence/(1.+(metric/2.25)**3)
                    if "trend45" in info:
                        # Remove the component that would apply a forward
                        # forecast to an earlier state. Bound each channel
                        # independently so that one bad probe cannot dominate.
                        pivot, trend_sd, weights = info["trend45"]
                        tracks = (p[:, [1, 32, 17]]-pivot)/trend_sd
                        motion = np.clip(tracks, -4., 4.)@weights
                        # Thermal displacement also inflates the whitened
                        # residual on hot engines. Retain a wider local band.
                        hot = _unit((info["heat"]-1.)/2.)
                        short_hot = hot*_unit(-2.*event["vote"])
                        wide = confidence/(1.+(metric/(2.25+2.*hot))**3)
                        match += hot*(wide-match)
                        support += weak*(match-support)
                        support *= 1.-weak*short_hot*(.25+.75*hot)*_unit(-motion)
                        # Only reinforce an existing match on forward motion.
                        forward = .5*weak*confidence*_unit(motion)
                        support += forward*support*(1.-support)
                        # In a split fleet the vote can contradict observed
                        # lifetime. Require a full release span of evidence
                        # above fleet life before using the signed prior.
                        width = max(1., 3.*info["period"])
                        long_life = _unit((info["lifetime"]-h["typical"])/width)
                        prior = long_life*(event["vote"]-novelty)-(1.-long_life)
                        target += weak*(1.-hot)*np.clip(2.*prior, -2., 2.)
                    else:
                        support += weak*(match-support)
                    if "thermal44" in info:
                        # A thermal change unresolved in the steady reading
                        # can distort the inferred wear increment. Compare
                        # the dynamic discrepancy to this engine's own mean.
                        drift = p[:, 33]-p[:, 7]-info["thermal44"]
                        target += weak*np.clip(drift, -2., 2.)
                        if "trend45" in info and "cadence46" in info:
                            # Weak vote: the same noisy motion affected both
                            # phase and inverse wear. Shrink that innovation
                            # towards cadence and retain relative heat drift.
                            thermal = drift-info["phase_shift"]
                            change = .25*(info["cadence46"]-target+thermal)
                            # For a short-lived route, discount the old short
                            # prior when measured wear is still within the
                            # uncertainty band of the last labelled flight.
                            short = _unit((h["typical"]-info["lifetime"])/info["period"])
                            first = (q-event["pressure"]*p[:, 17]-info["mean"][0])/info["sd"][0]
                            change += 2.*short*(1.-hot)*_unit(1.-.5*first)
                            # The inverse clock and the fleet vote share the
                            # same wear channels. Once wear advances, avoid
                            # charging the long-life displacement twice.
                            change -= (1.-short)*_unit(first)*fleet_shift
                            # A rejection can keep this readout in service
                            # beyond the next block. Fade only the upward
                            # credit once the inferred life falls below the
                            # block center, without counting queries.
                            recent = _unit(1.+(target-info["cadence46"])/info["period"])
                            change = np.where(change > 0., recent*change, change)
                            target += weak*np.clip(change, -3., 3.)
                            if "interval47" in info:
                                # Integrate the wear increment against a
                                # discrete delay with no signed route shift.
                                clock = info["interval47"]
                                observed = q-.2*p[:, 17]
                                deviation = (observed[:, None]-clock["expected"])/1.2
                                odds = clock["log_mass"]-.5*deviation**2
                                weights = np.exp(odds-odds.max(1, keepdims=True))
                                cycles = np.arange(weights.shape[1]-1, -1, -1)
                                estimate = (weights*cycles).sum(1)/weights.sum(1)
                                target += .75*weak*np.clip(estimate-target, -6., 6.)
                                if "progress48" in info:
                                    # A weak fleet decision makes absolute age and
                                    # wear correlated. Favor the relative clock for
                                    # forward motion, undo it for backward evidence.
                                    age = info["progress48"]
                                    movement = (observed-age["origin"])/age["scatter"]
                                    advancing = _unit(2.+movement)
                                    # A compressed lifetime is poorly identified
                                    # by a noisy first block. Rely on paired sensor
                                    # differences there, avoiding a second boost
                                    # to the same interval estimate.
                                    resolved = weak if info["lifetime"] >= h["typical"] else 0.
                                    shift = .75*resolved*np.clip(estimate-target, -4., 4.)
                                    shift += reconcile(h, p, info)
                                    target += np.clip(shift, -3., 3.)
                                    support += resolved*(advancing*np.sqrt(_unit(support))-support)
    return target.clip(0., h["max_rul"]), np.where(p[:, 6], support, 0.)



def compare_readout(h, x, y):
    """Ablate only the newest enabled readout at the same accepted gain."""
    from device_state import predict as serve
    component = ("transition49" if "transition49" in h["renewal"] else
                 "progress48" if "progress48" in h["renewal"] else
                 "interval47" if "interval47" in h["renewal"] else
                 "cadence46" if "cadence46" in h["renewal"] else "trend45")
    old = dict(h, renewal={k: v for k, v in h["renewal"].items() if k != component})
    prior = serve(old, x)
    deployed = serve(h, x)
    delta = deployed-prior
    audit = dict(component=component, n=len(y), changed=int(np.count_nonzero(abs(delta) > 1.e-7)),
                 shift=float(delta.mean()), previous=float(np.sqrt(np.mean((prior-y)**2))),
                 current=float(np.sqrt(np.mean((deployed-y)**2))))
    if component in ("progress48", "transition49"):
        # Score the same accepted clock with its temporary layer disabled.
        # Labels are used only for the aggregate report, never for training.
        durable = serve({k: v for k, v in h.items() if k != "renewal"}, x)
        audit.update(durable=float(np.sqrt(np.mean((durable-y)**2))),
                     prior_bias=float(np.mean(prior-y)), bias=float(np.mean(deployed-y)),
                     improved=int((abs(deployed-y)+1.e-7 < abs(prior-y)).sum()),
                     worsened=int((abs(prior-y)+1.e-7 < abs(deployed-y)).sum()))
    return audit


def review(parent, child, train, before, val, original):
    """Keep the durable veto and log which readout survived model selection."""
    import transition_v49
    fitted = child.meta["signal_v5"].get("renewal") or {}
    result, verdict = previous.review(parent, child, train, before, val, original)
    if ("events" in fitted and not verdict["passed"]
            and "scale" in parent.meta["signal_v5"] and train["new"].sum() <= 5
            and "posterior" not in parent.meta["signal_v5"]
            and not parent.meta["signal_v5"].get("renewal")):
        # If a permanent clock cannot be trusted, score a short-lived
        # overlay on the unchanged parent. No rejected clock statistics
        # or consumed keys are retained. All labels remain available
        # for the permanent update after the next training release.
        import drift
        # The direction update assumes a calibrated clock. A pure overlay
        # can span several later rejections, so retain its original support
        # and recompute its gain without any unverified trend.
        fitted = {k: v for k, v in fitted.items() if k not in ("trend45", "cadence46", "interval47", "progress48")}
        frozen = dict(parent.meta["signal_v5"], renewal=fitted,
                      renew_method="rate", train=train["sha256"])
        previous_fit = child.meta["signal_v5"]
        child.meta["signal_v5"] = frozen
        limits = arrival.limits(before, fitted)
        for gain in (1., .75, .5, .25):
            fitted["gain"] = gain
            trial = drift.measure(child, val)
            if all(trial[k] <= cap+1.e-8 for k, cap in limits.items()):
                result = trial
                verdict["rate"].update(gain=gain, limits=limits, overlay=True,
                                       reason="temporary_only", reference=arrival._metrics(before),
                                       durable_reason=verdict["reason"], metrics=arrival._metrics(trial))
                verdict.update(temporary=True, renew="rate", passed=True,
                               validation=True, reason="overlay", risk=None)
                break
        else:
            # A permanent fit remains vetoed. Test only a forecast of the
            # accepted parent; its labels are still pending. A zero clock
            # gain isolates this proposal from the failed provisional path.
            if {"x", "new", "y"}.issubset(val):
                fitted["gain"] = 0.
                provisional = drift.measure(child, val)
                forecast_only = transition_v49.select(frozen, train, val, provisional, verdict["rate"])
            if "transition49" in fitted:
                result = forecast_only
                verdict["rate"].update(gain=0., overlay=True, reason="transition_only",
                                       transition_recovery=True,
                                       reference=arrival._metrics(provisional),
                                       durable_reason=verdict["reason"], metrics=arrival._metrics(result))
                verdict.update(temporary=True, temporary_rmse=result["rmse"],
                               renew="rate", passed=True, validation=True,
                               reason="overlay", risk=None)
            else:
                child.meta["signal_v5"] = previous_fit
    active = child.meta["signal_v5"].get("renewal") or {}
    if "events" in fitted:
        audit = verdict["rate"]
        audit["events"] = fitted["events"]
        audit["weak_route"] = fitted.get("weak44", 0.)
        audit["thermal_reference"] = fitted.get("thermal44")
        audit["active"] = bool(verdict["passed"] and verdict["validation"]
                               and verdict.get("temporary") and "events" in active)
        audit["trend_active"] = audit["active"] and "trend45" in active
        audit["cadence_active"] = audit["trend_active"] and "cadence46" in active
        audit["interval_active"] = audit["cadence_active"] and "interval47" in active
        audit["progress_active"] = audit["interval_active"] and "progress48" in active
        if audit["progress_active"]:
            audit["short_life"] = bool(active["lifetime"] < child.meta["signal_v5"]["typical"])
        if audit["interval_active"]:
            audit["interval_scale"] = active["interval47"]["span"]
        if audit["active"] and "transition49" not in active:
            result = transition_v49.select(child.meta["signal_v5"], train, val, result, audit)
            verdict.update(temporary_rmse=result["rmse"])
        audit["transition_active"] = "transition49" in active
        transition = active.get("transition49", {})
        audit["fleet_weight"] = transition.get("reliance", 0.)
        audit["overlap_weight"] = transition.get("overlap", {}).get("late", 0.)
        if (audit["trend_active"] or audit["transition_active"]) and "new" in val and val["new"].any():
            rows = val["new"]
            audit["trend_validation"] = compare_readout(
                child.meta["signal_v5"], val["x"][rows], val["y"][rows])
    return result, verdict
