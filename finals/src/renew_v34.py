"""C: short-lived readouts from a training release and a deployed-parent review."""
from copy import deepcopy
import numpy as np

from evidence import TrainingSplit
import lifetime_v32 as life

SPECS = {key: dict(method="joint", carry=True, renew=kind)
         for key, kind in (("A9", "local"), ("A10", "balance"), ("A11", "pace"))}

# Interval gain, extrapolation in strides, log-law gain, rate regularization.
PARAMS = {"local": (.65, 1.5, 1., 1.),
          "balance": (.20, 1.5, 1.5, 1.),
          "pace": (.10, 1., 1.5, 4.)}


def _unit(x):
    return np.clip(x, 0., 1.)


def prepare(parent, child, train, spec):
    if not isinstance(train, TrainingSplit) or not train.get("projected") or spec not in SPECS.values():
        raise ValueError("training release and renewal policy required")
    h = child.meta["signal_v5"]
    if child is parent or h is parent.meta["signal_v5"] or "life" not in h:
        raise ValueError("independent lifetime candidate required")
    valid = train["new"] & (train["x"][:, 6] > 0.)
    p, y = train["x"][valid], train["y"][valid]
    if not len(y):
        raise ValueError("valid training flights required")
    h["renew_method"] = kind = spec["renew"]
    h.pop("renewal", None)
    if len(y) < 3 or np.ptp(y) <= 0 or h.get("types"):
        return
    noise = max(h["noise"], .001)
    q = p[:, 1]
    span = float(np.ptp(y))
    stride = max(1., span/(len(y)-1))
    rate, evidence = _tail(h, p, y, PARAMS[kind][3])
    h["renewal"] = dict(kind=kind, stride=stride, bottom=float(y.min()), span=span,
                        scale=float(np.median(p[:, 3])), phase=float(p[:, 4].mean()),
                        q=float(q.mean()/noise), spread=max(1., float(np.ptp(q)/noise)),
                        heat=float(np.median(p[:, 7])), heat_sd=max(3., 2.*float(p[:, 7].std())),
                        rate=rate, evidence=evidence)


def _tail(h, p, y, penalty):
    noise = max(h["noise"], .001)
    q = p[:, 1]
    prior = h["kappa"]/max(1., h["clock"])
    # The log slope is anchored by the training fleet at failure. Weight
    # mature measurements by their precision on the log scale.
    logq = np.log(q.clip(noise))
    precision = _unit((q/noise-5.)/20.)**2
    scale = precision @ (y*y)
    eta = penalty*max(1., float(np.median(y)))**2
    rate = (precision @ (y*(h["life"]["end"]-logq))+eta*prior)/(scale+eta)
    return float(np.clip(rate, .65*prior, 1.5*prior)), float(precision.mean())


def predict(h, p, base):
    info = h.get("renewal")
    if not info or h.get("types") or h.get("regional"):
        return base
    return _read(h, p, base, info, PARAMS[info["kind"]])


def _read(h, p, base, info, settings):
    local, steps, end, _ = settings
    q = p[:, 1]
    snr = q/max(.001, h["noise"])
    phase = p[:, 4]
    stride = info["stride"]
    floor = info["bottom"]
    # Near the wear floor, a point forecast is less reliable than the
    # observed interval. Only pull predictions near its continuation.
    wave = _unit((info["phase"]-.55)/.20)*_unit((phase-.38)/.22)
    wave *= _unit((16.-snr)/10.)*_unit((9.-info["q"])/5.)
    if np.any(wave):
        heat = (p[:, 7]-info["heat"])/info["heat_sd"]
        backward = np.minimum(snr-info["q"], 0.)/info["spread"]
        expected = floor-steps*stride
        width = max(info["span"], 2.*stride, .5*info["scale"])
        residual = expected-base
        weight = wave*np.exp(-.5*(heat*heat+backward**2+(residual/(1.5*width))**2))
        base = base+local*weight*np.clip(residual, -width, width)
    # On moderately resolved wear, a bounded inverse independent of the
    # fitted intercept limits the bias from extrapolating a short release.
    mid = _unit((snr-6.)/8.)*_unit((22.-snr)/6.)*_unit((.82-phase)/.15)
    if np.any(mid):
        inverse = (h["life"]["end"]-np.log(q.clip(.01)))*h["clock"]/h["kappa"]
        spread = p[:, 3].clip(1., 4.)
        base = base+.25*mid*np.clip(inverse-base, -spread, spread)
    # Gradually replace the weak-signal interval by the terminal log law.
    support = _unit((snr-20.)/25.)*_unit((.35-phase)/.16)*info["evidence"]
    if np.any(support):
        estimate = (h["life"]["end"]-np.log(q.clip(.01)))/info["rate"]
        radius = np.maximum(1., p[:, 3])
        base = base+end*support*np.clip(estimate-base, -radius, radius)
    return np.where(p[:, 6], np.clip(base, 0., h["max_rul"]), p[:, 5])


def _relative(before, after, slack):
    return (after["rmse"] <= 1.04*before["rmse"]+1.e-8
            and after.get("historic_rmse", 0.) <= 1.04*before.get("historic_rmse", 0.)+1.e-8
            and after["worst_loss"] <= 1.10*before["worst_loss"]+1.e-8
            and after.get("fresh_rmse", 0.) <= before.get("fresh_rmse", 0.)+slack)


def frontier_options(info):
    """Keep original order. Only soften a rejected standalone bound."""
    yield True, info, 1.
    yield True, None, 0.
    yield False, info, 1.
    for gain in (.75, .5, .25):
        yield False, dict(info, support=info["support"]*gain), gain


def review(parent, child, train, before, val, original):
    """Review the clock independently, then assess a bounded local readout."""
    import drift
    old = parent.meta["signal_v5"]
    head = child.meta["signal_v5"]
    kind = head["renew_method"]
    info = head.pop("renewal", None)
    carry = head.get("carry")
    # Prior temporary estimates can affect the deployed baseline, never
    # the stable clock comparator. Work on a copy of the prior model.
    reference = parent
    base = before
    if "renewal" in old:
        reference = deepcopy(parent)
        reference.meta["signal_v5"].pop("renewal")
        base = drift.measure(reference, val)
    measured, verdict = original(reference, child, train, base, val)
    h = child.meta["signal_v5"]
    h["renew_method"] = kind
    verdict.update(renew=kind, deployed_rmse=before["rmse"], recovered=False)
    if not verdict["passed"] or not verdict["validation"]:
        # A v27 anchor veto is not decisive. Require a well-supported,
        # low-wear release and improvement against the deployed parent.
        if ("fresh_rmse" not in before or not info or "posterior" in old or not h.get("limit") or h.get("types")
                or verdict.get("reason") != "validation" or not life.frontier(h, train)):
            return measured, verdict
        risk = max(.001, verdict["cycle_noise"])
        ref, probe = verdict["forward_rmse"]
        strong = (measured["rmse"] < before["rmse"]
                  and measured["historic_rmse"] < before["historic_rmse"]
                  and measured["worst_loss"] <= 1.20*before["worst_loss"]
                  and measured["fresh_rmse"] <= before["fresh_rmse"]+2.*risk
                  and probe <= ref+risk and info["span"] > risk)
        if not strong:
            return measured, verdict
        verdict.update(passed=True, validation=True, risk=None, reason="deployed",
                       recovered=True, durable_rmse=measured["rmse"])
        # Recheck temporary readouts without admitting a worse long clock.
        trial = h.copy()
        for use_curve, cap, gain in frontier_options(life.frontier(h, train)):
            if use_curve and not carry:
                continue
            if use_curve:
                h["carry"] = carry
            if cap is not None:
                h["frontier"] = cap
            alt = drift.measure(child, val)
            if (alt["rmse"] <= before["rmse"] and alt["historic_rmse"] <= before["historic_rmse"]
                    and alt["worst_loss"] <= 1.20*before["worst_loss"]
                    and alt["fresh_rmse"] <= before["fresh_rmse"]+2.*risk):
                verdict.update(carry=use_curve, frontier=cap is not None, frontier_gain=gain)
                measured = alt
                break
            h = child.meta["signal_v5"] = trial.copy()
    if info and not h.get("regional"):
        h["renewal"] = info
        updated = drift.measure(child, val)
        passed = _relative(measured, updated, .5*info["stride"])
        verdict.update(temporary=bool(passed), temporary_rmse=updated["rmse"])
        if passed:
            measured = updated
        else:
            h.pop("renewal")
    if verdict["recovered"] and (
            measured["rmse"] > 1.20*before["rmse"]+1.e-8
            or measured.get("historic_rmse", 0.) > 1.20*before.get("historic_rmse", 0.)+1.e-8
            or measured["worst_loss"] > 1.40*before["worst_loss"]+1.e-8):
        verdict.update(passed=False, validation=False, reason="actual_parent", risk="validation")
    return measured, verdict
