"""First-release C policy. Marginalise uncertain engine age and wear rate."""
import numpy as np

import renew_v36 as arrival

SPECS = {"A15": dict(method="joint", carry=True, renew="rate", renew38=True)}


def prepare(parent, child, train, spec):
    """Share A14's support checks, never its single-rate forecast."""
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
    gaps = np.diff(np.sort(y))
    regularity = np.exp(-(gaps.std()/(.22*max(1., gaps.mean())))**4)
    noise = max(.001, h["noise"])
    # A run of adjacent flights is also possible under sparse sampling.
    # Mix in a broader interval while a long horizon is still plausible.
    early = np.clip((y.max()/h["typical"]-.6)/.25, 0., 1.)
    uncertain = float(regularity*early*np.clip(2.-gaps.mean(), 0., 1.))
    period = info["period"]
    bottom = float(y.min())
    # Time between entry into service and the oldest labelled observation
    # is latent. Positive quadrature nodes express fractions of a cadence.
    ages = period*np.array([.2, .4, .8, 1.2, 2.])
    lifetime = y.max()+ages
    rates = h["kappa"]/lifetime
    residual = (x[:, 1]-np.exp(-rates[:, None]*y))/noise
    offsets = residual.mean(axis=1)-1./(1.+len(y))
    # Compare rates after profiling the sensor intercept. The population
    # scale and spread come exclusively from the source training devices.
    spread = max(1., np.std(np.asarray(h["profiles"])[:, 0])/noise)
    logp = np.log([1., 2., 2., 1., .5])
    logp -= .5*((lifetime-h["typical"])/max(h["scatter"], 5.))**2
    logp -= .5*((residual-offsets[:, None])**2).sum(axis=1)
    logp -= .5*(offsets/spread)**2
    mass = np.exp(logp-logp.max())
    mass /= mass.sum()
    # The first release identifies sampling regularity. For an irregular
    # release pool its rate with the remaining span on the fleet phase grid.
    knots = (len(h["life"]["phase"])-1)/2
    pace = max(1., bottom/max(1., knots-len(y)))
    period = float(period+.5*(pace-period)*(1.-regularity))
    lag = np.linspace(1., bottom, min(64, int(bottom)))
    rul = bottom-lag
    mean = np.exp(-rates[:, None]*rul)/noise+offsets[:, None]
    # In regular runs trust the observed cadence over noisy wear readings.
    sd = np.hypot(1.+.4*regularity, .03*mean)
    def log_gap(step):
        time = lag/step
        return 1.75*np.log(time)-time-np.log(step)

    # Keep the possibility of irregular sampling after a dense first batch.
    interval = log_gap(period)
    reference = max(1., h["typical"]/knots)
    if period < reference and mass@lifetime >= .8*h["typical"]:
        interval = np.logaddexp(interval, log_gap(reference)+np.log(.20+.5*uncertain))
    prior = logp[:, None]+interval-np.log(sd)
    # Large q on the anchor batch lowers the cold RUL but increases
    # the fitted sensor intercept, pushing inverse RUL on the *next*
    # batch upwards. Recenter this intercept error in cycle units.
    # Use only the innovation against the frozen, pre-update parent.
    import device_state
    cold_error = np.median(device_state.predict(parent.meta["signal_v5"], x)-y)
    radius = max(1., 6.*noise*h["typical"])
    shift = float(.5*(1.-regularity)*np.clip(cold_error, -radius, radius))
    rul = np.clip(rul+shift, 0., bottom-.5)
    rate = float(mass@rates)
    info.update(kind="rate", phase_shift=shift, period=period, rate=rate,
                rate_sd=float(np.sqrt(mass@((rates-rate)**2))),
                regularity=float(regularity), lifetime=float(mass@lifetime),
                offset=float(mass@offsets), prior=prior.ravel().tolist(),
                mean=mean.ravel().tolist(), sd=sd.ravel().tolist(),
                rul=np.broadcast_to(rul, mean.shape).ravel().tolist())


def predict(h, p, base):
    # Flattened rate x RUL posterior uses A14's row-local support and cap.
    return arrival.predict(h, p, base)


def review(parent, child, train, before, val, original):
    """Retain R7 durable vetoes and audit the temporary readout separately."""
    info = child.meta["signal_v5"].get("renewal")
    measured, verdict = arrival.review(parent, child, train, before, val, original)
    audit = verdict.pop("arrival")
    if (info and audit.get("reason") == "prior_recovery"
            and verdict.get("recovered") and not verdict.get("temporary")
            and verdict["passed"] and verdict["validation"]):
        # The clock passed the deployed-parent checks but the local
        # forecast did not. Test the rate posterior against the accepted
        # clock, retaining all parent bounds. Never fit a second clock.
        h = child.meta["signal_v5"]
        previous = h.copy()
        h.update(renewal=info, renew_method="rate")

        def accepted(*_):
            return measured, dict(verdict)

        alt, checked = arrival.review(parent, child, train, before, val, accepted)
        safe = checked.get("temporary") and all(
            alt[k] <= limit*before[k]+1.e-8
            for k, limit in (("rmse", 1.2), ("historic_rmse", 1.2), ("worst_loss", 1.4))
            if k in before)
        audit["after_recovery"] = checked.pop("arrival")
        if safe:
            measured, verdict = alt, checked
            verdict["renew"] = "rate"
        else:
            child.meta["signal_v5"] = previous
    if info:
        audit.update(phase_shift=info["phase_shift"], rate_sd=info["rate_sd"], regularity=info["regularity"])
    verdict["rate"] = audit
    if verdict.get("renew") == "arrival":
        verdict["renew"] = "rate"
    return measured, verdict
