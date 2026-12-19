"""C only. Scale a frozen life estimate using train-only evidence."""
from copy import deepcopy

import numpy as np

from evidence import TrainingSplit


def fit_health(head, train, thermal):
    """Project out common gas wear before estimating the temperature residual."""
    from cold_start import _gas
    if not isinstance(train, TrainingSplit) or train.get("projected"):
        raise ValueError("original training rows required")
    spans = head["fleet"]["curves"]["spans"]
    mask = train["y"] > 30.
    if mask.sum() < 12 or min(spans) <= 0. or len(spans) < 3:
        return None
    z = _gas(head, train["x"][mask, 46:81])
    design = np.column_stack((np.ones(len(z)), z[:, 2]))
    t = thermal[mask, 1]
    coef = np.linalg.lstsq(design, t, rcond=None)[0]
    residual = t-design @ coef
    power = residual @ residual
    gain = (residual @ train["y"][mask])/max(power, 1.e-8)
    return dict(mean=float(np.mean(spans)), sd=float(np.std(spans, ddof=1)),
                coef=coef.tolist(), gain=float(gain))


def cold_estimate(head, x, thermal, p, window, curves, deployed, initial):
    """Map fleet curves to fractions of their own life before averaging."""
    from cold_start import _gas
    h = head["cohort"]
    spread = h["sd"]
    gas = x[:, 46:81]
    active = np.clip((p-30.)/15., 0., 1.)*gas.any(1)
    if spread < 1.e-6 or not active.any():
        return deployed
    z = _gas(head, gas)
    b, slope = h["coef"]
    residual = thermal[:, 1]-(b+slope*z[:, 2])
    thermal_shift = np.clip(h["gain"]*residual, -4., 4.)

    spans = head["fleet"]["curves"]["spans"]
    fraction = np.clip(curves/spans, 0., 1.)
    central = np.median(fraction, axis=1)
    direction = np.tanh((p+window-2.*np.median(curves, axis=1))/spread)
    ceiling = curves.max(axis=1)
    # Extend life only in the healthy region with independent support.
    young = np.clip(5.*(central-.65), 0., 1.)
    margin = np.clip((ceiling-deployed)/spread, 0., 1.)
    longer = central*(h["mean"]+1.25*spread)
    slow = (2./3.)*young*margin*np.maximum(direction, 0.)*np.clip(longer-deployed, -spread, spread)
    shorter = np.quantile(fraction, .25, axis=1)*(h["mean"]-spread)
    fast = .5*np.clip(3.*(central-.5), 0., 1.)*np.maximum(-direction, 0.)*np.clip(shorter-deployed, -spread, 0.)
    # Near the flat start of the curves, age is poorly resolved. Only
    # increase the discount as the inferred wear becomes measurable.
    fast *= np.clip(3.*(1.-central), 0., 1.)
    # Positive divergence already has its own line fit. Limit the new
    # scale estimate to the complementary regime, and never extend life
    # when the signal is above the support of every trajectory.
    slow *= np.clip((ceiling-p)/spread, 0., 1.)*np.clip((p+spread-deployed)/spread, 0., 1.)
    contrast = np.clip((thermal[:, 0]-thermal[:, 1])/.01, 0., 1.)
    estimate = deployed+contrast*(thermal_shift+slow+fast)
    # A high prediction outside every training trajectory gets limited
    # backing from the frozen CPU network, never an unconditional switch.
    excess = np.clip((estimate-ceiling)/spread, 0., 1.)
    estimate += .6*excess*np.clip(initial-estimate, -spread, 0.)
    return (deployed+active*(estimate-deployed)).clip(0., head["max_rul"])


def fit_scale(head, train, spec):
    """One shrinkage estimate. Cross-check its direction on held-out train rows."""
    if not isinstance(train, TrainingSplit) or not train.get("projected"):
        raise ValueError("released training projections required")
    mask = train["new"]
    x, y = train["x"][mask], train["y"][mask]
    n = len(y)
    life = head["fleet"]["curves"]["length"]
    if n < 4 or life <= 0. or spec["method"] != "envelope":
        return None
    ref = x[:, -1]
    if np.any(ref <= .25*life) or np.ptp(y) > .4*life:
        return None
    error = ref-y
    center = float(np.median(error))
    noise = float(1.4826*np.median(abs(error-center)))
    if np.mean(error > 0.) < .75 or center <= max(noise, .02*life):
        return None
    # Compare the frozen readout with the higher-stability reference.
    # The error of each estimate is measured before exposing its own label.
    shrink = n/(n+1.)
    best = np.mean(error**2)
    chosen = None
    for column in (-1, 0):
        reference = x[:, column]
        if np.any(reference <= .25*life):
            continue
        ratio = np.clip(y/reference, .70, 1.30)
        # Leave-one-out medians in O(n log n) instead of n full copies.
        order = np.argsort(ratio)
        ranks = np.empty(n, dtype=int)
        ranks[order] = np.arange(n)
        lower, upper = (n-2)//2, (n-1)//2
        held = .5*(ratio[order[lower+(ranks <= lower)]]+ratio[order[upper+(ranks <= upper)]])
        proposal = reference*(1.+shrink*(held-1.))
        trial = np.clip(proposal, .70*ref, ref)-y
        cost = np.mean(trial**2)
        if cost >= best or np.mean(abs(trial)<abs(error)) < .75:
            continue
        best = cost
        chosen = dict(n=n, column=column, gain=1.,
                      signature=float(np.median(x[:, 1])),
                      width=float(max(.01, 2.*np.std(x[:, 1]))),
                      ratio=float(1.+shrink*(np.median(ratio)-1.)),
                      level=float(np.median(ref)), anchor=float(np.median(x[:, 0])),
                      error=center, noise=noise,
                      loo_mae=[float(np.mean(abs(v))) for v in (error, trial)])
    return chosen


def apply_scale(head, x, result):
    """A local cap relative to the cold expert, never a second subtraction."""
    fit = head["scale_readout"]
    life = head["fleet"]["curves"]["length"]
    distance = np.maximum(abs(x[:, -1]-fit["level"]), abs(x[:, 0]-fit["anchor"]))
    weight = np.clip(2.-distance/(.13*life), 0., 1.)
    weight *= np.exp(-.5*((x[:, 1]-fit["signature"])/fit["width"])**2)
    cap = np.maximum(.70*x[:, -1], x[:, fit["column"]]*fit["ratio"])
    return np.maximum(0., result+fit["gain"]*weight*np.minimum(0., cap-result))


def review_scale(parent, child, train, before, val):
    """Keep the persistent candidate only if it passes without the short readout."""
    import drift
    head = child.meta["signal_v5"]
    fit = head.pop("scale_readout")
    raw, report = drift.select_update("C", parent, child, train, before, val)
    accepted = report["passed"] and report["validation"]
    baseline = raw if accepted else before
    if not accepted:
        # Keep the entire old core if only the scale qualifies.
        original = head
        head = deepcopy(parent.meta["signal_v5"])
        head["train"] = train["sha256"]
        child.meta["signal_v5"] = head
    head["scale_readout"] = fit
    rejected = []
    for gain in (1., .5, .25, .125):
        fit["gain"] = gain
        after = drift.measure(child, val)
        ok = (drift.accept("C", before, after)
              and after["rmse"] <= 1.02*baseline["rmse"]
              and after["worst_loss"] <= 1.04*baseline["worst_loss"]
              and after.get("historic_rmse", 0.) <= 1.02*baseline.get("historic_rmse", 0.)
              and after.get("fresh_rmse", after["rmse"]) < baseline.get("fresh_rmse", baseline["rmse"]))
        if ok:
            forward = drift.forward_review("C", parent, child, train, before, after)
            if not forward["passed"]:
                rejected.append(forward["risk"] or forward["reason"])
                continue
            return after, dict(passed=True, validation=True, risk=None, reason="pass",
                               retained_core=not accepted, core_review=report,
                               scale=fit, forward_check=forward["reason"], deployed_rmse=[before["rmse"], after["rmse"]])
    if not accepted:
        child.meta["signal_v5"] = original
    else:
        head.pop("scale_readout")
    return raw, dict(report, scale_rejected=rejected or ["validation"])
