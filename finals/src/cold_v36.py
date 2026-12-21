"""An absolute flight clock and an independently bounded deployment weight for C."""
import numpy as np

import cold_v35
import life_state
from evidence import TrainingSplit


def _unit(x):
    return np.clip(x, 0., 1.)


def _coordinates(h, x):
    whole = life_state._flight(h, x)-h["mean"]
    legs = x[:, 85:219].reshape(len(x), 2, 67)
    gas = legs[:, :, 55:] - legs[:, :, :55] @ h["condition"] - h["mean"]
    response = np.column_stack((whole, gas.mean(1), gas[:, 0]-gas[:, 1]))
    return whole @ h["axis"]-h["origin"], response


def fit(h, train, groups):
    """Learn the early inverse slope and cross-channel support on sources only."""
    if not isinstance(train, TrainingSplit) or train.get("projected") or len(groups) < 2:
        raise ValueError("independent source trajectories required")
    x, y = train["x"], train["y"]
    q, response = _coordinates(h, x)
    early, slopes = [], []
    for group in groups:
        scale = max(1., y[group].max())
        near = group[y[group] > .60*scale]
        if len(near) < 3:
            continue
        dq = q[near]-q[near].mean()
        if dq@dq > 1.e-12:
            slopes.append(float(-(dq @ (y[near]-y[near].mean())) / (scale*(dq@dq))))
        early.append(group[y[group] > .35*scale])
    if not slopes:
        raise ValueError("insufficient early wear variation")
    # Residualize the three gas views against fleet wear before judging novelty.
    ids = np.concatenate(early)
    center, origin = response[ids].mean(0), q[ids].mean()
    axis = ((q[ids]-origin) @ response[ids])/max(1.e-8, np.sum((q[ids]-origin)**2))
    diff = response[ids]-center-(q[ids, None]-origin)*axis
    sd = diff.std(0).clip(1.e-10)
    a = diff/sd
    gram = a.T@a/len(a)+.05*np.eye(a.shape[1])
    inv = np.linalg.solve(np.linalg.cholesky(gram), np.eye(len(gram))).T
    radius = max(1.e-6, float(np.quantile(np.linalg.norm(a@inv, axis=1), .95)))
    transform = inv/(radius*sd[:, None])
    return dict(slope=float(np.median(slopes).clip(1., 12.)),
                correction=cold_v35.fit(h, train, groups),
                center=center.tolist(), origin=float(origin), axis=axis.tolist(),
                transform=transform.tolist())


def project(h, x, p):
    """Predict absolute cycles from a single flight without a previous RUL input."""
    state = h["independent"]
    q, response = _coordinates(h, x)
    z = response-state["center"]-(q[:, None]-state["origin"])*state["axis"]
    radius = np.linalg.norm(z @ state["transform"], axis=1)
    shift = cold_v35.project({"scale": state["correction"]}, x, p)
    scale = max(h["typical"], 1.)
    phase, heat, novelty, skew = p[:, 4], p[:, 7], p[:, 8], p[:, 9]
    trend = np.tanh(4.*skew)
    # A broad lifespan distribution weakens the long-tail extrapolation.
    long = 1.-.6*_unit((h["scatter"]/scale-.10)/.15)
    horizon = scale*(1.+.20*long*_unit(trend)-.15*_unit(-trend))
    wear = .9*(q-shift)+.1*p[:, 12]
    broad = horizon-state["slope"]*scale*wear+1.5*p[:, 17]
    # Require agreement of thermal and multichannel evidence. Compare two
    # independent finite-impulse-response equilibria with the estimated phase.
    hot = _unit((heat-1.)/2.)*_unit(.5+np.maximum(-skew, novelty))*_unit(radius)
    steady = phase*scale
    delta = .35*(p[:, 16]-steady)-.2*(p[:, 15]-steady)
    warm = scale*(.90-.8*state["slope"]*q)+3.*p[:, 17]+delta
    warm -= .25*np.maximum(.8*scale-steady, 0.)+.1*np.maximum(heat-4., 0.)
    early = broad+hot*(warm-broad)
    # The early-life inverse is ill-conditioned near failure.
    age = -np.log(q.clip(1.e-4, 1.))/max(.001, h["kappa"])
    resolved = scale*age*(1.+(.12*trend+.03)*_unit(phase/.5))
    mature = .5*(resolved+p[:, 14])
    strength = _unit((phase-.60+.11*hot)/.10)
    prediction = np.clip(mature+strength*(early-mature), 0., h["max_rul"])
    # A novel operating point needs independent evidence of accelerated
    # wear from both the thermal response and the skew of the fleet.
    agreement = _unit(-skew)*_unit((heat-1.)/3.)*_unit(radius)
    trust = (1.-novelty**2)+novelty**2*agreement
    # For common conditions prefer the population curve once the wear signal
    # is resolved. In the weak-signal interval compare long and short filters.
    weak = _unit(1.-.5*q/max(h["noise"], .001))
    consistent = _unit(.5-.5*(p[:, 15]-p[:, 16])/p[:, 3].clip(1.))
    ordinary = .25+.75*weak*consistent
    weight = ordinary+(1.-ordinary)*novelty**2
    support = .65*_unit((phase-.56)/.16)*trust*weight
    if len(h["profiles"]) < 3:
        # The skew is unidentifiable from two trajectories.
        support.fill(0.)
    return np.column_stack((np.where(p[:, 6], prediction, p[:, 5]),
                            np.where(p[:, 6], support, 0.), shift))


def cold(h, p, base):
    """Separate deployment from the independent estimate so both are testable."""
    if "posterior" in h or "independent" not in h:
        return base
    reference = cold_v35.cold({"scale": True, "max_rul": h["max_rul"]},
                              np.column_stack((p[:, :18], p[:, 20])), base)
    gap = np.clip(p[:, 18]-reference, -4., 4.)
    # The operating-point calibration is local to this flight. Do not undo
    # it when the population clock moves in the opposite direction.
    delta = p[:, 19]*gap
    conflict = delta*(reference-base) < -1.e-8
    adjusted = np.clip(reference+np.where(conflict, 0., delta), 0., h["max_rul"])
    return np.where(p[:, 6], adjusted, base)
