"""Use finite healthy exposure when cold gas-path wear is below resolution."""
import numpy as np

import life_state
import response_v38 as response
import thermal


def _unit(x):
    return np.clip(x, 0., 1.)


def fit(h, train, groups):
    state = response.fit(h, train, groups)
    z = life_state._flight(h, train["x"])-h["mean"]
    heat = thermal.score(h, z, z @ h["axis"]-h["origin"])
    # A population thermal score is not standardized on young engines alone.
    # Estimate their lower support from within-engine quantiles, not from a
    # particular target flight. Each engine contributes one interval.
    early = [heat[g[train["y"][g] >= .75*train["y"][g].max()]] for g in groups]
    edge = min(float(np.quantile(u, .1)) for u in early)
    width = max(.5, float(np.median([np.std(u) for u in early])))
    # q = offset + amplitude * exp(-rate * RUL). Between commissioning
    # and the four-noise crossing, a near-zero reading cannot resolve age.
    # Integrate the uniform age prior over each such interval.
    _, amplitude, rate, _, life = np.asarray(h["profiles"]).T
    noise = max(h["noise"], h["resolution"], .001)
    remaining = -np.log(4.*noise/amplitude.clip(1.e-6))/rate.clip(1.e-6)
    censored = .5*(life+np.clip(remaining, 0., life))
    # For extrapolations guard against loss on shorter service lives.
    tail = np.sort(censored)[:(len(groups)+1)//2].mean()
    state.update(edge=edge, width=width, tail=float(tail), noise=float(noise))
    return state


def project(h, x, p):
    return response.project(h, x, p)


def cold(h, p, base):
    state = h.get("response38")
    if "posterior" in h or not state or state.get("use_scale") or len(h["profiles"]) < 3:
        return base
    directional = response.cold(h, p, base)
    snr = p[:, 1]/state["noise"]
    # A skew vote on a tiny fleet is fragile. Require strong agreement
    # before extending a weakly observed life, even on familiar routes.
    weak = _unit((4.-snr)/2.)
    support = _unit((p[:, 9]-.5)*2.)
    below = _unit((state["edge"]-p[:, 7])/state["width"])
    allowed = 1.-weak*_unit(1.-p[:, 7])*(1.-support*_unit(snr/2.)*(1.-below))
    delta = directional-base
    value = base+np.minimum(delta, 0.)+allowed*np.maximum(delta, 0.)
    # When both orthogonal modes and the temperature residual leave
    # training support, treat unresolved wear as censored rather than new.
    ambiguity = weak*_unit((p[:, 4]-.65)/.15)
    risk = ambiguity*below*p[:, 8]
    target = state["tail"]+support*_unit(1.+snr/2.)*(h["typical"]-state["tail"])
    value += risk*np.clip(target-value, -p[:, 3], p[:, 3])
    # A displaced sensor baseline can also make wear look too advanced.
    # Require both dynamic time scales to put the engine earlier in life.
    dynamic = np.minimum(p[:, 14], p[:, 16])
    spread = np.maximum(p[:, 3], 1.)
    coherent = _unit((dynamic-value)/spread-1.)
    regain = p[:, 8]*support*coherent*_unit((p[:, 4]-.4)/.2)*(1.-weak)
    value += regain*np.clip(dynamic-value, 0., 2.*spread)
    return np.where(p[:, 6], value.clip(0., h["max_rul"]), base)


def select(child, val, before):
    """Screen one fit. If its extension fails, test the precomputed scale."""
    import signals
    if not val.get("projected"):
        raise ValueError("exact deployment projections required")
    head = child.meta["signal_v5"]
    after = signals.measure(child, val)
    if "response38" not in head or "posterior" in head:
        return after

    def acceptable(scores):
        return scores["rmse"] < before["rmse"] and signals.guard(before, scores)

    receipt = head["launch_selection"] = dict(clock=after["rmse"], readout="clock")
    if acceptable(after):
        return after
    # Disable just the final readout. Feature layout, training statistics,
    # projection cache and durable updates are identical across both views.
    head["response38"]["use_scale"] = True
    alt = signals.measure(child, val)
    receipt.update(scale=alt["rmse"])
    if acceptable(alt):
        receipt.update(readout="scale")
        return alt
    head["response38"].pop("use_scale")
    receipt.update(readout="rejected")
    return after
