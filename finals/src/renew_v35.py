"""First-release wear likelihood on top of the approved short-term readout."""
import numpy as np

import renew_v34 as previous
from renew_v34 import SPECS, _unit


def prepare(parent, child, train, spec):
    """Integrate uncertainty in the clock using newly released training rows."""
    previous.prepare(parent, child, train, spec)
    h = child.meta["signal_v5"]
    old = parent.meta["signal_v5"]
    info = h.get("renewal")
    if "posterior" in old or not info or info["phase"] <= .52 or info["bottom"] <= 1.:
        return
    import device_state
    valid = train["new"] & (train["x"][:, 6] > 0.)
    x, y = train["x"][valid], train["y"][valid]
    err = device_state.predict(old, x)-y
    consistency = float(err.mean()/max(1., np.sqrt(np.mean(err**2))))
    noise = max(h["noise"], .001)
    mass, a, b = np.asarray(h["posterior"]).T
    rates = np.asarray(h["rates"])
    # Use at most 32 quadrature nodes, independent of the query sequence.
    # A diffuse waiting time prior decays with the observed training stride.
    span = info["bottom"]
    elapsed = np.linspace(.5, span-.5, min(32, int(span)))
    life = span-elapsed
    readings = (a[:, None]+b[:, None]*np.exp(-rates[:, None]*life))/noise
    mu = mass @ readings
    sd = np.sqrt(1.5**2+mass @ ((readings-mu)**2))
    prior = -elapsed/(3.*info["stride"])-np.log(sd)
    info["continuation"] = dict(mean=mu.tolist(), scale=sd.tolist(),
                                logprior=prior.tolist(), rul=life.tolist(),
                                reg=float(x[:, 2].mean()), radius=max(.5, 3.*float(x[:, 2].std())),
                                spread=max(1., float(x[:, 1].std())/noise),
                                heat=float(x[:, 7].mean()), heat_sd=max(2., 2.5*float(x[:, 7].std())),
                                consistency=consistency)


def predict(h, p, base):
    """Apply a soft upper bound only when current wear supports progression."""
    out = previous.predict(h, p, base)
    info = h.get("renewal")
    if not info or h.get("types") or h.get("regional") or "continuation" not in info:
        return out
    k = info["continuation"]
    q = p[:, 1]/max(h["noise"], .001)
    progress = (q-info["q"])/k["spread"]
    support = _unit((info["phase"]-.52)/.20)*_unit((p[:, 4]-.33)/.25)*_unit((16.-q)/6.)
    support *= _unit(progress+.25)
    if not np.any(support):
        return out
    heat = (p[:, 7]-k["heat"])/k["heat_sd"]
    reg = (p[:, 2]-k["reg"])/k["radius"]
    weight = support*np.exp(-.5*(heat**2+reg**2))*(.75+.25*k["consistency"])
    radius = .5*np.maximum(2., p[:, 3])
    odds = np.asarray(k["logprior"])-.5*((q[:, None]-k["mean"])/k["scale"])**2
    mass = np.exp(odds-odds.max(1, keepdims=True))
    target = (mass*np.asarray(k["rul"])).sum(1)/mass.sum(1)
    return np.where(p[:, 6], np.maximum(0., out+weight*np.clip(target-out, -radius, 0.)), out)


def review(parent, child, train, before, val, original):
    """A short forecast cannot rescue a rejected clock or change its fit."""
    import drift
    info = child.meta["signal_v5"].get("renewal")
    layer = info.pop("continuation", None) if info else None
    after, verdict = previous.review(parent, child, train, before, val, original)
    if not layer or not (verdict["passed"] and verdict["validation"] and verdict.get("temporary")):
        return after, verdict
    info = child.meta["signal_v5"]["renewal"]
    info["continuation"] = layer
    trial = drift.measure(child, val)
    passed = previous._relative(after, trial, .5*info["stride"])
    if verdict.get("recovered"):
        passed = passed and all(trial[key] <= factor*before[key]+1.e-8
                                for key, factor in (("rmse", 1.20), ("historic_rmse", 1.20), ("worst_loss", 1.40)))
    verdict.update(continuation=bool(passed), continuation_rmse=trial["rmse"])
    if passed:
        return trial, verdict
    info.pop("continuation")
    return after, verdict
