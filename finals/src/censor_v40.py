"""Guard a cold forecast against an unstable cross-device lifetime vote."""
import numpy as np
from censor_v39 import fit as fit_previous, project, select, cold as previous


def _unit(x):
    return np.clip(x, 0., 1.)


def steady(h, p, base):
    value = previous(h, p, base)
    state = h.get("response38")
    if "posterior" in h or not state or state.get("use_scale") or len(h["profiles"]) < 3:
        return value
    # Distinguish an unresolved wear clock from the short-life consensus.
    phase, vote = p[:, 4], p[:, 9]
    snr = (p[:, 1]-p[:, 18])/state["noise"]
    heat = _unit((p[:, 7]-1.)/2.)
    novelty = p[:, 8]
    slow = _unit(vote)
    spread = np.maximum(p[:, 3], 1.)
    stable = _unit((abs(vote)-.60)/.25)
    early = _unit((phase-.6)/.2)

    # Retain some of the first-stage innovation when instantaneous age is
    # resolving. For long-service consensus use the directional readout.
    launch = np.clip(value-p[:, 13], -3., 3.)
    directional = np.clip(p[:, 19]-value, -spread, spread)
    # Only push the directional estimate when the change from launch
    # exceeds a cycle. Shrink an unsupported innovation slightly.
    evidence = _unit((abs(launch)-1.)/2.)
    update = .3*evidence*directional-.1*(1.-evidence)*launch
    delta = (1.-novelty)*(.5*(1.-slow)*launch+slow*update)

    # In a small fleet the sign of mean minus median can flip near a
    # crossing of the wear curves. Pool weak votes toward a healthy prior.
    center = phase*(h["typical"]+.75*h["scatter"]*_unit(-vote))+p[:, 17]
    shallow = state["tail"]+p[:, 17]
    reserve = _unit(.5+2.*vote)*_unit((3.-snr)/2.)
    target = center+reserve*(shallow-center)
    ambiguity = (1.-stable)*(1.-heat)*(1.-novelty)
    delta += .5*ambiguity*np.clip(target-value, -spread, spread)

    # Correct a displaced sensor baseline only if both time scales put
    # the engine earlier in life and the long-service prior agrees.
    dynamic = np.minimum(p[:, 14], p[:, 16])
    lower = _unit((phase-.4)/.2)*stable*slow*novelty*np.clip(dynamic-value, 0., spread)
    adjusted = np.clip(value+early*delta+lower, 0., h["max_rul"])
    return np.where(p[:, 6], adjusted, base)


def consensus(h, p, base, *, require_sign=False):
    """Cross-check fleet skew against two independent response channels."""
    value = steady(h, p, base)
    state = h.get("response38")
    if "posterior" in h or not state or state.get("use_scale") or len(h["profiles"]) < 3:
        return value

    span, scatter = h["typical"], h["scatter"]
    phase, novelty, vote = p[:, 4], p[:, 8], p[:, 9]
    snr = (p[:, 1]-p[:, 18])/state["noise"]
    spread = np.maximum(p[:, 3], 1.)
    early = _unit((phase-.5)/.25)
    cool = 1.-_unit((p[:, 7]-1.)/2.)
    stable = _unit((abs(vote)-.8)/.15)

    # The sign of mean minus median can invert if one source is added.
    # Regularize indecisive forecasts only within thermal and auxiliary
    # support. Keep a shorter prior while the wear clock is unresolved.
    support = cool*_unit(8.*p[:, 2])*(1.-novelty)
    resolved = _unit((snr-2.)/1.5)*_unit(-2.*vote)
    prior = ((1.-resolved)*(span-scatter)
             + resolved*phase*(span+scatter)+p[:, 17])
    pool = .85*(1.-stable)*_unit((.75-vote)/.25)*np.clip(prior-value, -1.5*spread, 1.5*spread)

    # An almost symmetric ensemble offers no directional evidence.
    # In that limit use the steady estimate, not the signed pool.
    if require_sign:
        pool *= _unit((abs(vote)-.25)/.25)

    # With a strong skew retain a bounded sensor innovation. When
    # launch and steady differ use the directional readout. Otherwise
    # test the gap between the slow clock and the forecast band.
    gap = _unit((value-p[:, 13]-1.)/2.)
    slow = .5*gap*(p[:, 19]-value)+.1*(1.-gap)*(p[:, 16]-value+1.15*spread)
    adjust = (_unit(-vote)*np.clip(1.-3.*p[:, 2], -1., 1.)
              + _unit(vote)*np.clip(slow, -1.5, 1.5))
    change = support*(pool+stable*adjust)

    # Outside support a baseline shift can mimic age. A negative vote
    # requires BOTH clocks to contradict it, observable wear and no
    # thermal alarm. A stable positive vote and thermal
    # displacement permit a bounded reserve.
    common = np.minimum(p[:, 14], p[:, 16])
    regain = .5*cool*_unit(-vote)*_unit((snr-2.)/2.)*np.clip(common-value-.8*spread, 0., spread)
    reserve = (span+.5*scatter)*(1.-.2*_unit((snr-4.)/8.))+p[:, 17]
    regain += .8*_unit(abs(p[:, 7]))*stable*_unit(vote)*np.clip(reserve-value, 0., 1.5*spread)
    adjusted = np.clip(value+early*(change+novelty*regain), 0., h["max_rul"])
    return np.where(p[:, 6], adjusted, base)


def response42(h, p, base):
    """Resolve a split fleet vote using the relative-age, long-life and hot-condition responses."""
    value = consensus(h, p, base, require_sign=True)
    state = h.get("response38")
    if "posterior" in h or not state or state.get("use_scale") or len(h["profiles"]) < 3:
        return value

    mode, heat, novelty, vote = p[:, 2], p[:, 7], p[:, 8], p[:, 9]
    relative, long_life, hot = p[:, 14:17].T
    early = _unit((p[:, 4]-.45)/.25)
    spread = np.maximum(p[:, 3], 1.)
    cool = _unit((.5-heat)/1.5)
    trusted = _unit((abs(vote)-.7)/.2)

    # With a decisive vote, keep the innovation beyond launch noise.
    # For long service, retain a small contribution from the hot-condition estimate
    # at the upper edge of the prediction band.
    gap = np.clip(value-p[:, 13], -spread, spread)
    innovation = .2*gap*(1.-novelty)*_unit((abs(gap)-1.)/2.)
    bound = np.clip(hot+1.5*spread-value, -spread, spread)
    change = trusted*cool*(innovation+.12*_unit(vote)*_unit(3.*mode)*bound)

    # The long-life estimate alone can saturate. Discount by a full spread
    # unless both other estimates separate from the plateau. Only resolve
    # ambiguous or displaced observations with some evidence of age.
    separation = _unit((long_life-relative)/spread)*_unit((long_life-hot)/spread)
    target = long_life-spread*(1.-separation)
    support = (1.-trusted*(1.-novelty))*(1.-_unit(-vote)*trusted*novelty)
    healthy = _unit((long_life/h["typical"]-.65)/.3)
    evidence = _unit(p[:, 1]/(4.*state["noise"])+novelty*(1.+_unit(-heat)))
    margin = _unit((long_life-value)/spread-.5)
    change += (healthy*support*cool*evidence*margin
               * np.clip(target-value, 0., 1.5*spread))

    # If the thermal residual and auxiliary mode indicate a hot route
    # and both other estimates contradict a high forecast, cap the
    # correction at one spread. Preserve a decisive fleet vote.
    alarm = _unit(-2.*mode)*_unit(heat)*(1.-trusted)
    change += alarm*np.clip(np.maximum(relative, hot)-value, -spread, 0.)
    adjusted = np.clip(value+early*change, 0., h["max_rul"])
    return np.where((p[:, 6] != 0) & (long_life > 0.), adjusted, value)


def fit(h, train, groups):
    """Estimate wear, thermal residual and lifetime from dynamic equilibria."""
    import life_state
    import thermal
    state = fit_previous(h, train, groups)
    state["sensor43"] = sensor_model(h, train["x"])
    x, y = train["x"], train["y"]
    # Do not ask a linear response model to explain end-of-life acceleration.
    rows = np.concatenate([g[y[g] > .4*y[g].max()] for g in groups])
    z = life_state._flight(h, x[rows])-h["mean"]
    q = z@h["axis"]-h["origin"]
    target = np.column_stack((q/max(h["noise"], .001), thermal.score(h, z, q), y[rows]))
    raw = x[rows, 219:255]
    center = raw.mean(0)
    scale = raw.std(0).clip(1.e-10)
    features = (raw-center)/scale
    mean = target.mean(0)
    gram = features.T@features+1.e-4*len(rows)*np.eye(features.shape[1])
    projection = np.linalg.solve(gram, features.T@(target-mean))/scale[:, None]
    state["flight43"] = dict(center=center.tolist(), projection=projection.tolist(),
                             mean=mean.tolist())
    return state


def flight(h, x):
    """One projection shared by the three time-domain cross-checks."""
    state = h["response38"]["flight43"]
    return (x[:, 219:255]-state["center"])@state["projection"]+state["mean"]


def transient43(h, p, base):
    """Reconcile the steady gas path with the transient equilibrium."""
    state = h.get("response38")
    if not state or "flight43" not in state or p.shape[1] < 35:
        return response42(h, p, base)
    value = consensus(h, p, base)
    if "posterior" in h or state.get("use_scale") or len(h["profiles"]) < 3:
        return value
    dynamic, heat, life = p[:, 32:35].T
    noise = max(h["noise"], .001)
    gap = p[:, 1]/noise-dynamic
    spread = np.maximum(p[:, 3], 1.)
    sensitivity = state["slope"]*noise*h["typical"]
    # Require a discrepancy beyond the wear noise floor AND a lifetime
    # estimate on the same side. Bound the response by the smaller signal.
    steps = np.clip(.6*sensitivity*gap, -spread, spread)
    target = life+.5*h["scatter"]*_unit(-heat)
    change = _unit(abs(gap)-1.5)*np.clip(target-value, np.minimum(steps, 0.), np.maximum(steps, 0.))
    # Discount ambiguous votes only if the equilibrium model reports
    # additional thermal stress beyond the measured temperature.
    # A hot but stable route does not merit a second penalty.
    weak = _unit((.95-abs(p[:, 9]))/.25)
    prior = h["typical"]-h["scatter"]-.65*sensitivity*dynamic
    dynamic_cap = _unit((heat-.5)/1.5)*np.minimum(prior-value, 0.)
    change += weak*_unit(heat-p[:, 7]-.5)*np.maximum(dynamic_cap, -spread)
    # A coherent offset can move both clocks. Test the orthogonal
    # machine mode for displacement relative to healthy training spread.
    if "regime_scale" in h:
        mode = abs(p[:, 2]-h["regime_center"][0])/h["regime_scale"][0]
        displaced = _unit((mode-2.)/3.)
        # For reliable long-life agreement, shrink an extreme estimate
        # toward the typical service span. Otherwise the weak vote can
        # only remove a fraction of excess life on a cool plateau.
        anchor = h["typical"]-value
        shrink = (1.-weak)*_unit(p[:, 9])*_unit(abs(anchor)/spread)
        regular = shrink*np.clip(anchor, -spread, spread)
        limit = .5*weak*_unit(1.-p[:, 7])*np.clip(anchor-h["scatter"], -spread, 0.)
        change += displaced*(regular+limit)
    early = _unit((p[:, 4]-.4)/.25)
    adjusted = np.clip(value+early*np.clip(change, -spread, spread), 0., h["max_rul"])
    return np.where(p[:, 6], adjusted, value)


def sensor_model(h, x):
    """Fit a single-transducer consistency test on source flights only.

    A sensor gain is additive in log space. Temperature and pressure
    ratios use adjacent channels, so a fault can move two ratios in
    opposite directions. The two efficiency terms use their Jacobian
    about the training mean. Whiten including the normal wear variation.
    """
    import life_state
    z = life_state._flight(h, x)-h["mean"]
    level = x[:, 73:85].mean(0)
    if min(level[1], level[2], level[5], level[6]) <= 1.e-8:
        return None
    directions = np.zeros((10, 12))
    directions[0, 0] = 1.
    for j in (1, 2, 3, 5):
        directions[j, j:j+2] = (1., -1.)
    directions[4, 4] = 1.
    directions[6, [6, 11]] = (1., -1.)
    directions[7, 7] = directions[8, 8] = directions[9, 11] = 1.
    directions[:, 9] = directions[:, 1]/level[1]-directions[:, 5]/level[5]
    directions[:, 10] = directions[:, 2]/level[2]-directions[:, 6]/level[6]
    cov = z.T@z/len(z)
    cov.flat[::13] += max(1.e-15, 1.e-6*np.trace(cov)/12.)
    precision = np.linalg.solve(cov, np.eye(12))
    scores = precision@directions.T
    norm = np.sqrt(np.diag(directions@scores))
    radius = float(np.sqrt(np.max(np.sum((z@precision)*z, axis=1))))
    return dict(precision=precision.tolist(), scores=(scores/norm).tolist(),
                shifts=(directions/norm[:, None]).tolist(), radius=radius)


def restore(h, x):
    """Require an extreme, isolated, physically consistent log-gain error.

    Return the input object on the ordinary path. Correct the same
    additive component in static, climb/descent and FIR intercepts.
    Neither the raw starter nor the underlying signals are rewritten.
    """
    import life_state
    test = h.get("response38", {}).get("sensor43")
    if not test or x.shape[1] != 257:
        return x
    z = life_state._flight(h, x)-h["mean"]
    score = z@test["scores"]
    best = np.argmax(abs(score), axis=1)
    amplitude = score[np.arange(len(x)), best]
    # T50 alone carries the independent thermal health mode. An
    # apparent isolated T50 shift is indistinguishable from wear.
    flagged = (best != 4) & (x[:, -1] > 0.) & (abs(amplitude) > 2.*test["radius"])
    if not flagged.any():
        return x
    energy = np.sum((z@test["precision"])*z, axis=1)
    flagged &= amplitude**2 > .9*energy
    if not flagged.any():
        return x
    shift = amplitude[flagged, None]*np.asarray(test["shifts"])[best[flagged]]
    result = x.copy()
    for col in (73, 140, 207, 219, 231, 243):
        result[flagged, col:col+12] -= shift
    return result


def cold(h, p, base):
    """Shrink split votes to the measured early wear slope, per flight."""
    value = transient43(h, p, base)
    if h.get("launch_complete"):
        return value
    state = h.get("response38")
    if (not state or "flight43" not in state or p.shape[1] < 35
            or "regime_scale" not in h or "posterior" in h
            or state.get("use_scale") or len(h["profiles"]) < 3):
        return value

    phase, heat, novelty, vote = p[:, 4], p[:, 7], p[:, 8], p[:, 9]
    firm = _unit((abs(vote)-.7)/.15)
    cool = _unit((2.-heat)/2.)
    spread = np.maximum(p[:, 3], 1.)

    # A weak vote previously pooled to a constant even as wear grew.
    # Use the initial slope of the source trajectories independently
    # of vote direction. Allow less service reserve for displaced
    # regimes, especially where a cool baseline may conceal wear.
    reserve = h["scatter"]*(.2+.5*novelty*(1.+cool))
    age = .8*h["typical"]*state["slope"]*p[:, 1]
    target = h["typical"]-reserve-age+p[:, 17]
    pool = np.clip(target-value, -spread, spread)

    # With agreement, use only a small thermal innovation. Reconcile
    # low equilibrium temperatures with the short/long route prior.
    # Saturate on hot routes to avoid counting thermal stress twice.
    equilibrium = p[:, 33]
    lag = (_unit(-vote)*(cool*(equilibrium+1.)+_unit(heat-2.))
           + _unit(vote)*cool*(equilibrium+.6))
    change = .45*(1.-firm)*pool+.3*firm*np.clip(lag, -2., 2.)
    early = _unit((phase-.65)/.2)
    adjusted = np.clip(value+early*change, 0., h["max_rul"])
    return np.where(p[:, 6], adjusted, value)
