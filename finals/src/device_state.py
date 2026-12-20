"""Cold-start experts and bounded device updates for C."""
from copy import deepcopy
from hashlib import sha256
import json

import numpy as np

from evidence import TrainingSplit
import device_prior
import life_state as core
from life_state import sections, UPDATE
import thermal
import starter_guard as guard
import cold_v27
import cold_v28

INITIAL = {"A7": {"family": "typed", "risk": "adaptive"},
           "A5": {"family": "typed", "risk": "pooled"}}
WIDTH = 11


def fit(parent, train, spec):
    if not isinstance(train, TrainingSplit):
        raise ValueError("verified training split required")
    x, y = train["x"], train["y"]
    if not train.get("projected"):
        if spec not in INITIAL.values():
            raise ValueError("unknown fleet policy")
        child = core.fit(parent, train, core.INITIAL["A7"])
        h = child.meta["signal_v5"]
        z = core._flight(h, x)-h["mean"]
        groups = [g for g in sections(y) if len(g) >= 12 and np.ptp(y[g]) > 0.]
        h.update(transfer=28, spec=spec, thermal=thermal.fit_type(h, z))
        h.update(device_prior.fit(h, z, groups))
        # The official starter stays frozen. Give each trajectory a single
        # vote in its healthy reference, regardless of the number of flights.
        start = parent.predict(x[:, :18])
        h["cold_band"] = cold_v27.fit(h, train, groups, start)
        h["healthy_mlp"] = float(np.mean([
            start[g[y[g] >= .75*y[g].max()]].mean() for g in groups]))
        # Complete the last binned knot at the measured end of each lifetime.
        wear = z @ h["axis"]-h["origin"]
        for (knots, labels), group in zip(h["curves"], groups, strict=True):
            last = group[np.argmin(y[group])]
            if wear[last] > knots[-1]:
                knots.append(float(wear[last]))
                labels.append(float(y[last]))
        h.pop("anchor")
        h["anchor"] = sha256(json.dumps(h, sort_keys=True, allow_nan=False).encode()).hexdigest()
        h["consumed"] = [key.hex() for key in train.get("keys", ())]
        return child
    if spec not in UPDATE.values() or parent.meta["signal_v5"]["train"] == train["sha256"]:
        raise ValueError("unknown policy or duplicate release")
    m = train["new"] & (x[:, 6] > 0.)
    if not m.any():
        raise ValueError("no new gas observations")
    child = deepcopy(parent)
    h = child.meta["signal_v5"]
    h.update(thermal.updates(h, x[m], y[m], spec["method"]))
    h["limit"] = guard.fit_limit(h, x[m], y[m])
    h["limit_only"] = False
    h["consumed"].extend(k.hex() for k, used in zip(train.get("keys", ()), m) if used)
    h["train"] = train["sha256"]
    return child


def project(model, x):
    h = model.meta["signal_v5"]
    p = core.project(model, x)
    z = core._flight(h, x)-h["mean"]
    q = p[:, 1]
    cold, novelty, vote = device_prior.predict(h, q, z @ h["auxiliary"], p[:, 0], p[:, 4])
    heat = thermal.score(h, z, q)
    starter = guard.cold(h, p, novelty, vote, heat, cold.copy())
    if h["spec"]["risk"] == "pooled":
        cold += .5*(1.-novelty)*(p[:, 0]-cold)
    p[:, 0] = np.where(p[:, 6], cold, p[:, 5])
    return np.column_stack((p, heat, novelty, vote, np.where(p[:, 6], starter, p[:, 5])))


def predict(h, p):
    if p.ndim != 2 or p.shape[1] != WIDTH or not np.isfinite(p).all():
        raise ValueError("invalid device projection")
    # Never feed the transient correction into the limit fit or long clock.
    if "posterior" not in h:
        return cold_v28.components(h, p)[0]
    return guard.predict(h, p)


def transfer(h, x, y, method):
    # Compare like-for-like long clocks on the lower-RUL half of this release.
    # The actual parent and child (including any cold or regional readouts)
    # are evaluated separately on the same validation rows.
    order = np.argsort(-y, kind="stable")
    if len(y) < 2:
        return [0., 0.]
    fit, held = np.array_split(order, 2)
    probe = dict(h, **thermal.updates(h, x[fit], y[fit], method))
    return [float(np.sqrt(np.mean((thermal.predict(model, x[held])-y[held])**2))) for model in (h, probe)]


def _review(parent, child, train, before, val):
    import drift
    m = train["new"] & (train["x"][:, 6] > 0.)
    x, y = train["x"][m], train["y"][m]
    h, c = (v.meta["signal_v5"] for v in (parent, child))
    old, new = transfer(h, x, y, c["method"])
    after = drift.measure(child, val)
    ok, safe, identifiable, resolution = _screen(h, x, y, old, new, before, after)
    reference = None
    if ok and "posterior" not in h:
        # Do not promote a permanent clock solely because a transient
        # correction made its comparator weaker. Use the same audit rows.
        pilot = drift.score_projection(h, val, guard.predict(h, val["x"]))
        reference, _, _, _ = _screen(h, x, y, old, new, pilot, after)
        ok = ok and reference
    return after, dict(passed=ok, validation=bool(safe), forward_rmse=[old, new],
                       reference_passed=reference,
                       resolved=bool(identifiable), cycle_noise=float(resolution),
                       clock=c["clock"], seen=c["seen"], method=c["method"],
                       reason="pass" if ok else "validation" if not safe else "reference" if reference is False else "transfer",
                       risk=None if ok else "transfer")


def _screen(h, x, y, old, new, before, after):
    safe = all(k not in before or after[k] <= factor*before[k]+1.e-8
               for k, factor in (("rmse", 1.20), ("historic_rmse", 1.20), ("worst_loss", 1.40)))
    fresh = after.get("fresh_rmse", after["rmse"])
    prior = before.get("fresh_rmse", before["rmse"])
    # Error propagation through inverse exponential wear in units of cycles.
    noise = max(h["noise"], .001)
    rate = np.median(np.asarray(h["profiles"])[:, 2])
    resolution = noise/(max(x[:, 1].mean(), noise)*rate)
    identifiable = x[:, 1].mean() > 6.*noise or np.ptp(x[:, 1]) > 4.*noise
    supported = identifiable and new <= old+1.5*resolution
    forward = new < old and fresh <= max(before["rmse"], prior)
    recovery = fresh < prior and new < min(old+1., 1.25*old)
    ok = bool(len(y) >= 2 and safe and (supported or forward or recovery))
    if len(h["profiles"]) < 3:
        # Without a majority group the historical fleet is a weak reference.
        # Retain global bounds and allow an absolute margin for sampling noise.
        margin = .25*h["scatter"]
        safe = (after["rmse"] <= 1.20*before["rmse"]+margin
                and after["worst_loss"] <= 1.40*before["worst_loss"]+margin)
        ok = bool(len(y) >= 2 and safe and (new <= old+1.5*resolution or fresh < prior+resolution))
    return ok, safe, identifiable, resolution


def evidence(parent, train):
    if not isinstance(train, TrainingSplit):
        raise ValueError("training data required")
    if not train.get("projected"):
        return core.evidence(parent, train)
    h = parent.meta["signal_v5"]
    mask = train["new"] & (train["x"][:, 6] > 0.)
    x, y = train["x"][mask], train["y"][mask]
    if not len(y):
        return [0]
    e = y-predict(h, x)
    snr = x[:, 1]/max(h["noise"], .001)
    return [len(y), h.get("seen", 0), float(np.median(e)), float(np.ptp(y)),
            float(np.mean(x[:, 8])), float(np.mean(x[:, 9])), float(snr.mean()), float(np.ptp(snr))]


def _limit_safe(before, alt):
    return (alt["rmse"] <= before["rmse"]*1.08 and alt["worst_loss"] <= before["worst_loss"]*1.20
            and alt.get("fresh_rmse", 0.) <= before.get("fresh_rmse", 0.)+2.)


def review(parent, child, train, before, val):
    h, fitted = (v.meta["signal_v5"] for v in (parent, child))
    if "posterior" in h:
        return _select(parent, child, train, before, val)
    # Fix the reference for choosing a long, limited or regional readout.
    # A temporary bias must not change which fallback paths get tried.
    import drift
    reference = drift.score_projection(h, val, cold_v27.components(h, val["x"])[0])
    after, verdict = _select(parent, child, train, reference, val)
    if not verdict["passed"]:
        return after, verdict
    # Recheck the chosen readout against the actual deployed parent.
    # All ver27 checks already passed. For the extra veto only, allow
    # up to half a cycle of aggregate variation, never more than the
    # original comparator. Keep the fresh point at its actual error.
    baseline = dict(before)
    for key in ("rmse", "worst_loss", "historic_rmse"):
        if key in before:
            baseline[key] = min(reference[key], before[key]+.5)
    if verdict.get("limit_only"):
        safe = _limit_safe(baseline, after)
    else:
        m = train["new"] & (train["x"][:, 6] > 0.)
        _, safe, _, _ = _screen(h, train["x"][m], train["y"][m],
                                *verdict["forward_rmse"], baseline, after)
    verdict["deployed_safe"] = bool(safe)
    if not safe:
        child.meta["signal_v5"] = fitted
        verdict.update(passed=False, validation=False, reason="deployed", risk="transfer")
        return drift.measure(child, val), verdict
    return after, verdict


def _select(parent, child, train, before, val):
    measured, verdict = _review(parent, child, train, before, val)
    h, c = (v.meta["signal_v5"] for v in (parent, child))
    if verdict["passed"]:
        return measured, verdict
    # The same fit can supply a low-wear ceiling when its global rate is
    # unreliable. Do not displace an already deployed long clock with it.
    if c.get("limit") and ("posterior" not in h or h.get("limit_only")):
        import drift
        child.meta["signal_v5"] = dict(c, limit_only=True)
        alt = drift.measure(child, val)
        if _limit_safe(before, alt):
            verdict.update(passed=True, validation=True, reason="pass", risk=None,
                           limit_only=True, unrestricted_rmse=measured["rmse"])
            return alt, verdict
        child.meta["signal_v5"] = c
    if verdict["validation"]:
        return measured, verdict
    x = train["x"][train["new"] & (train["x"][:, 6] > 0.)]
    trial = guard.localize(h, c, x)
    if trial is None:
        return measured, verdict
    # Test discrete readouts of the same fit, without relaxing the checks.
    # A damped update also has to beat the deployed model on new audit rows.
    for gain in (1., .5, .25):
        child.meta["signal_v5"] = dict(trial, regional_gain=gain)
        filtered, checked = _review(parent, child, train, before, val)
        improves = filtered.get("fresh_rmse", filtered["rmse"]) < before.get("fresh_rmse", before["rmse"])
        if checked["passed"] and checked["validation"] and (gain == 1. or improves):
            checked.update(regional=True, regional_gain=gain, unrestricted_rmse=measured["rmse"])
            return filtered, checked
    child.meta["signal_v5"] = c
    return measured, verdict
