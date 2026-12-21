"""Guard a cold forecast against an unstable cross-device lifetime vote."""
import numpy as np
from censor_v39 import fit, project, select, cold as previous


def _unit(x):
    return np.clip(x, 0., 1.)


def cold(h, p, base):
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
