"""Guard a cold forecast against an unstable cross-device lifetime vote."""
import numpy as np
from censor_v39 import fit, project, select, cold as previous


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


def cold(h, p, base):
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
