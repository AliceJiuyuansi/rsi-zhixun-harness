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
import health_v29
import response_v30
import lifetime_v32 as life
import innovation_v33 as innovation
import engine_v34
import renew_v35
import renew_v36
import update_v39
import censor_v40
import terminal_v40 as terminal
import atlas_v52 as atlas
from signals import PLANS

INITIAL = {key: PLANS["C"][key] for key in ("A7", "A5", "A3", "A4", "A6")}
INITIAL["A1"] = dict(INITIAL["A6"], lifetime=True)
UPDATE = dict(UPDATE, A1=dict(method="joint", carry=True))
COLD = {"A1": INITIAL["A1"], **{key: dict(INITIAL["A1"], engine=name)
                                    for key, name in (("A9", "health"), ("A10", "curve"), ("A11", "robust"))}}
COLD35 = {"A1": INITIAL["A1"], "A12": dict(INITIAL["A1"], scale=True)}
COLD36 = {**COLD35, "A13": dict(INITIAL["A1"], independent=True)}
ADAPT = {**UPDATE, **renew_v35.SPECS}


COLD38 = {"A12": COLD35["A12"], "A16": dict(COLD35["A12"], response38=True)}


def menu38(head, fresh):
    if not head:
        return dict(COLD38)
    if "posterior" not in head and fresh >= 3 and "innovation" in head:
        return {**renew_v36.SPECS, **update_v39.SPECS}
    return menu36(head, fresh)


def menu36(head, fresh):
    """Independent arrival requires a first batch, never a later release."""
    if not head:
        return {k: COLD36[k] for k in ("A1", "A13")}
    menu = {k: ADAPT[k] for k in ("A1", "A9", "A10")}
    if "posterior" not in head and fresh >= 3 and "innovation" in head:
        menu.update(renew_v36.SPECS)
    return menu

WIDTH = 17


def projection_width(head):
    if "response38" in head:
        extra = 3 if "flight43" in head["response38"] else 0
        return WIDTH+3+(12+extra if "fingerprint" in head else 0)
    if "independent" in head:
        return WIDTH+4
    if "scale" in head:
        return WIDTH+2
    if "engine" in head:
        return WIDTH+1+engine_v34.WIDTH
    if "innovation" in head:
        return WIDTH+1
    return WIDTH if "sysid" in head else 14 if "health" in head else 11


def fit(parent, train, spec):
    if not isinstance(train, TrainingSplit):
        raise ValueError("verified training split required")
    x, y = train["x"], train["y"]
    if not train.get("projected"):
        if (spec not in INITIAL.values() and spec not in COLD.values()
                and spec not in COLD36.values() and spec not in COLD38.values()):
            raise ValueError("unknown fleet policy")
        child = core.fit(parent, train, core.INITIAL["A7"])
        h = child.meta["signal_v5"]
        z = core._flight(h, x)-h["mean"]
        groups = [g for g in sections(y) if len(g) >= 12 and np.ptp(y[g]) > 0.]
        h.update(transfer=30 if x.shape[1] in (256, 257) else 29, spec=spec, thermal=thermal.fit_type(h, z))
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
        if spec.get("dynamic"):
            if x.shape[1] not in (256, 257):
                raise ValueError("missing flight dynamics")
            h["sysid"] = response_v30.fit(train, groups)
        if x.shape[1] in (220, 256, 257):
            # Pin the feature layout of the released directional estimator.
            prior = TrainingSplit(train, x=np.column_stack((x[:, :219], x[:, -1])))
            h["health"] = health_v29.fit(h, prior, groups)
        if spec.get("dynamic"):
            h["life"] = life.fit(h, train, groups)
            if spec.get("lifetime") and x.shape[1] == 257:
                h["innovation"] = innovation.fit(h, train, groups)
        if spec.get("independent"):
            if "innovation" not in h:
                raise ValueError("flight features required")
            import cold_v36
            h["independent"] = cold_v36.fit(h, train, groups)
        if spec.get("scale"):
            if "innovation" not in h:
                raise ValueError("complete flight matrix required")
            import cold_v35
            h["scale"] = cold_v35.fit(h, train, groups)
            if spec.get("response38"):
                h["response38"] = censor_v40.fit(h, train, groups)
                h["fingerprint"] = update_v39.fingerprint(h, z, groups)
        if spec.get("engine"):
            if "innovation" not in h:
                raise ValueError("complete flight matrix required")
            import affinity_v34
            h["affinity"] = affinity_v34.fit(h, train, groups)
            h["engine"] = engine_v34.fit(h, train, groups)
        if "sysid" in h:
            import distill_v32
            h["student"] = distill_v32.fit(child, train, groups)
        if "fingerprint" in h and groups:
            source = project(child, x)
            h["atlas52"] = atlas.library([(source[g], y[g]) for g in groups],
                                         max(.001, h["noise"])).tolist()
        h.pop("anchor")
        h["anchor"] = sha256(json.dumps(h, sort_keys=True, allow_nan=False).encode()).hexdigest()
        h["consumed"] = [key.hex() for key in train.get("keys", ())]
        return child
    observer = spec.get("observer")
    if observer:
        if spec not in atlas.SPECS.values() or not atlas.eligible(parent.meta["signal_v5"], train):
            raise ValueError("invalid first-release trajectory")
        spec = update_v39.SPECS["A15"]
    if (spec not in ADAPT.values() and spec not in renew_v36.SPECS.values()
            and spec not in update_v39.SPECS.values()) or parent.meta["signal_v5"]["train"] == train["sha256"]:
        raise ValueError("unknown policy or duplicate release")
    m = train["new"] & (x[:, 6] > 0.)
    if not m.any():
        raise ValueError("no new gas observations")
    parent = durable(parent)
    child = deepcopy(parent)
    h = child.meta["signal_v5"]
    h.pop("terminal", None)
    h.pop("renewal", None)
    h.pop("renew_method", None)
    h.pop("bridge", None)
    h.pop("frontier", None)
    h.pop("carry", None)
    if spec.get("carry"):
        if "life" not in h:
            raise ValueError("lifetime source required")
        h["carry"] = life.update(h, x[m], y[m])
    if "health" in h:
        extent = np.r_[y[m], h.get("observed_range", [])]
        h["observed_range"] = [float(extent.min()), float(extent.max())]
    h.update(thermal.updates(h, x[m], y[m], spec["method"]))
    h["limit"] = guard.fit_limit(h, x[m], y[m])
    h["limit_only"] = False
    h["consumed"].extend(k.hex() for k, used in zip(train.get("keys", ()), m) if used)
    h["train"] = train["sha256"]
    terminal.accumulate(h, x[m], y[m])
    if spec.get("renew"):
        layer = _layer(spec["renew"])
        layer.prepare(parent, child, train, spec)
    if observer:
        h["requested52"] = observer
    return child


def _layer(method):
    return {"arrival": renew_v36, "rate": update_v39}.get(method, renew_v35)


def project(model, x):
    h = model.meta["signal_v5"]
    x = censor_v40.restore(h, x)
    p = core.project(model, x)
    z = core._flight(h, x)-h["mean"]
    q = p[:, 1]
    cold, novelty, vote = device_prior.predict(h, q, z @ h["auxiliary"], p[:, 0], p[:, 4])
    return _profile(h, x, p, z, cold, novelty, vote)


def _profile(h, x, p, z, cold, novelty, vote):
    q = p[:, 1]
    heat = thermal.score(h, z, q)
    starter = guard.cold(h, p, novelty, vote, heat, cold.copy())
    launch = np.where(p[:, 6], starter, p[:, 5])
    if "health" in h and h["spec"].get("sensor") == "pulse":
        long = dict(h, spec=INITIAL["A7"])
        starter = guard.cold(long, p, novelty, vote, heat, cold.copy())
    elif h["spec"]["risk"] == "pooled":
        cold += .5*(1.-novelty)*(p[:, 0]-cold)
    p[:, 0] = np.where(p[:, 6], cold, p[:, 5])
    base = np.column_stack((p, heat, novelty, vote, np.where(p[:, 6], starter, p[:, 5])))
    if "health" not in h:
        return base
    profile = np.column_stack((base, health_v29.project(h, x[:, 85:219]), launch))
    if "sysid" in h:
        profile = response_v30.extend(h, profile, x)
        if "innovation" in h:
            profile = np.column_stack((profile, innovation.correction(h, profile, x)))
        if "independent" in h:
            import cold_v36
            estimate = cold_v36.project(h, x, profile)
            if estimate.shape != (len(x), 3) or not np.isfinite(estimate).all():
                raise ValueError("invalid independent estimate")
            profile = np.column_stack((profile, estimate))
        if "scale" in h:
            import cold_v35
            shift = cold_v35.project(h, x, profile)
            if shift.shape != (len(x),) or not np.isfinite(shift).all():
                raise ValueError("invalid scale adjustment")
            profile = np.column_stack((profile, shift))
            if "response38" in h:
                clock = censor_v40.project(h, x, profile)
                if clock.shape != (len(x), 1) or not np.isfinite(clock).all():
                    raise ValueError("invalid response clock")
                profile = np.column_stack((profile, clock))
                if "fingerprint" in h:
                    profile = np.column_stack((profile, update_v39.signature(h, z, q)))
                    if "flight43" in h["response38"]:
                        profile = np.column_stack((profile, censor_v40.flight(h, x)))
        if "engine" in h:
            extra = engine_v34.project(h, x, profile)
            if extra.shape != (len(x), engine_v34.WIDTH) or not np.isfinite(extra).all():
                raise ValueError("nonfinite equipment evidence")
            profile = np.column_stack((profile, extra))
    return profile


def predict(h, p, *, phase_reference=False):
    """Use the stable cold estimate only when fitting the phase offset."""
    if p.ndim != 2 or p.shape[1] != projection_width(h) or not np.isfinite(p).all():
        raise ValueError("invalid device projection")
    # Never feed the transient correction into the limit fit or long clock.
    if "posterior" not in h:
        if "health" in h:
            base = innovation.cold(h, p, life.cold(h, p))
            if "independent" in h:
                import cold_v36
                return cold_v36.cold(h, p, base)
            if "scale" in h:
                import cold_v35
                ref = cold_v35.cold(h, p, base)
                estimate = censor_v40.steady if phase_reference else censor_v40.cold
                readout = estimate(h, p, ref) if "response38" in h else ref
                if not h.get("renewal"):
                    return readout
                base = readout if h["renewal"].get("independent52") else update_v39.predict(h, p, readout)
                observer = h["renewal"].get("observer52")
                return atlas.apply(observer, p, base) if observer else base
            return engine_v34.cold(h, p, base) if "engine" in h else base
        return cold_v28.components(h, p)[0]
    base = guard.predict(h, p)
    if h.get("bridge") and h.get("limit_only") and h.get("limit"):
        base = health_v29.bridge(h, p, base)
    base = life.constrain(h.get("frontier"), p, life.read(h, p, base))
    layer = _layer(h.get("renew_method"))
    result = layer.predict(h, p, base) if h.get("renewal") else base
    observer = (h.get("renewal") or {}).get("observer52")
    if observer:
        result = atlas.apply(observer, p, result)
    return terminal.apply(h["terminal"], p, result) if "terminal" in h else result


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


def evidence(parent, train, *, residual=None):
    if not isinstance(train, TrainingSplit):
        raise ValueError("training data required")
    if not train.get("projected"):
        info = core.evidence(parent, train)
        if train["x"].shape[1] in (220, 256, 257):
            legs = train["x"][:, 85:219].reshape(-1, 2, 67)
            contrast = np.abs(legs[:, 0, 55:]-legs[:, 1, 55:]).mean(1)
            info.extend(float(t) for t in np.quantile(contrast, [.5, .9]))
        return info
    h = parent.meta["signal_v5"]
    mask = train["new"] & (train["x"][:, 6] > 0.)
    x, y = train["x"][mask], train["y"][mask]
    if not len(y):
        return [0]
    e = y-predict(h, x) if residual is None else residual
    snr = x[:, 1]/max(h["noise"], .001)
    info = [len(y), h.get("seen", 0), float(np.median(e)), float(np.ptp(y)),
            float(np.mean(x[:, 8])), float(np.mean(x[:, 9])), float(snr.mean()), float(np.ptp(snr))]
    if "health" in h:
        info.extend([float(np.median(x[:, 11]-x[:, 4])),
                     float(np.median((x[:, 12]-x[:, 1])/h["health"]["width"]))])
    if h.get("transfer") == 30:
        # Sign consistency and movement across the newly released training span.
        age = y-y.mean()
        spread = float(age @ age)
        slope = float(age @ (x[:, 1]-x[:, 1].mean()))/spread if spread else 0.
        info.extend([float(np.mean(e > 0.)), -slope*float(np.ptp(y))/max(h["noise"], .001)])
    if "life" in h:
        info.extend(life.evidence(h, x, y))
        info.append(int(bool(h["spec"].get("lifetime"))))
    return info


def _limit_safe(before, alt):
    return (alt["rmse"] <= before["rmse"]*1.08 and alt["worst_loss"] <= before["worst_loss"]*1.20
            and alt.get("fresh_rmse", 0.) <= before.get("fresh_rmse", 0.)+2.)


def durable(parent):
    # A temporary forecast can be published without committing a clock.
    # Keep the original labels outstanding until the durable fit succeeds.
    h = parent.meta["signal_v5"]
    if "posterior" in h and "observer52" in (h.get("renewal") or {}):
        reference = deepcopy(parent)
        del reference.meta["signal_v5"]["renewal"]["observer52"]
        return reference
    if "terminal" in h:
        # Strip only the temporary terminal readout. Sufficient statistics
        # remain available to the next fit, unchanged by model selection.
        reference = deepcopy(parent)
        reference.meta["signal_v5"].pop("terminal")
        return reference
    if "posterior" in h or not h.get("renewal"):
        return parent
    reference = deepcopy(parent)
    head = reference.meta["signal_v5"]
    head.pop("renewal")
    head.pop("renew_method", None)
    return reference


def review(parent, child, train, before, val):
    mode = child.meta["signal_v5"].pop("requested52", None)
    original = parent.meta["signal_v5"]
    reference = durable(parent)
    # Compare continuation strategies on the same calibrated reference,
    # independent of the launch-only reserve. A rejected candidate must
    # leave the deployed parent's readout and sufficient statistics intact.
    h = reference.meta["signal_v5"]
    end_launch = "posterior" not in h and "flight43" in h.get("response38", {})
    if end_launch and not h.get("launch_complete"):
        if reference is parent:
            reference = deepcopy(parent)
        reference.meta["signal_v5"]["launch_complete"] = True
    deployed = before
    if reference is not parent:
        import drift
        parent = reference
        before = drift.measure(parent, val)
    if child.meta["signal_v5"].get("renew_method"):
        layer = _layer(child.meta["signal_v5"]["renew_method"])
        result, verdict = layer.review(parent, child, train, before, val, _legacy_review)
    else:
        result, verdict = _legacy_review(parent, child, train, before, val)
    if end_launch:
        verdict["launch_handoff"] = dict(deployed=deployed["rmse"], reference=before["rmse"])
    # Diagnostics only. A temporary-only adoption keeps its first labels
    # pending. Skip that case to avoid scoring the readout on its own fit.
    if "posterior" in original and "trend45" in (original.get("renewal") or {}):
        rows = train["new"] & (train["x"][:, 6] > 0.)
        if rows.any():
            verdict["trend_followup"] = update_v39.compare_readout(
                original, train["x"][rows], train["y"][rows])
    if "posterior" in original and "observer52" in (original.get("renewal") or {}):
        x, y = atlas.batch(train)
        if len(y):
            def score(head):
                return float(np.sqrt(np.mean((predict(head, x)-y)**2)))
            verdict["followup52"] = dict(incumbent=score(h), served=score(original), n=len(y))
    result, verdict = terminal.select(child, val, result, verdict, before)
    if mode:
        return atlas.review(parent, child, train, val, result, verdict, mode)
    return result, verdict


def _legacy_review(parent, child, train, before, val):
    import drift
    # Decide on the permanent state first. Do not let a temporary readout
    # push a weak rate estimate past the transfer gate (or suppress a good one).
    carry = child.meta["signal_v5"].pop("carry", None)
    if any(parent.meta["signal_v5"].get(k) for k in ("carry", "frontier")):
        parent = deepcopy(parent)
        parent.meta["signal_v5"].pop("frontier", None)
        parent.meta["signal_v5"].pop("carry", None)
        before = drift.measure(parent, val)
    after, verdict = _durable(parent, child, train, before, val)
    if carry is None or not verdict["passed"] or not verdict["validation"]:
        return after, verdict
    h = child.meta["signal_v5"]
    h["carry"] = carry
    trial = drift.measure(child, val)
    good = (trial["rmse"] <= 1.04*after["rmse"] and trial["worst_loss"] <= 1.08*after["worst_loss"]
            and trial.get("fresh_rmse", 0.) <= after.get("fresh_rmse", 0.)+.5
            and trial.get("historic_rmse", 0.) <= 1.04*after.get("historic_rmse", 0.))
    verdict.update(carry=bool(good), durable_rmse=after["rmse"], transient_rmse=trial["rmse"])
    if good:
        after = trial
    else:
        h.pop("carry")
    # The recent interval may be useful even when the individual dynamic
    # curve is too noisy. Never override a rejected permanent update.
    bound = life.frontier(h, train)
    if bound:
        h["frontier"] = bound
        trial = drift.measure(child, val)
        safe = (_limit_safe(after, trial)
                and trial.get("historic_rmse", 0.) <= 1.04*after.get("historic_rmse", 0.))
        verdict.update(frontier=bool(safe), frontier_rmse=trial["rmse"])
        if safe:
            return trial, verdict
        h.pop("frontier")
    return after, verdict


def _durable(parent, child, train, before, val):
    h = parent.meta["signal_v5"]
    if "health" not in h:
        return _clock_review(parent, child, train, before, val)
    # Select the durable state against its own stable comparator. A temporary
    # extrapolation must neither unlock nor disqualify a long-term clock.
    import drift
    ref = guard.predict(h, val["x"]) if "posterior" in h else cold_v28.components(h, val["x"])[0]
    anchor = drift.score_projection(h, val, ref)
    after, check = _clock_review(parent, child, train, anchor, val)
    if not check["passed"]:
        return after, check
    c = child.meta["signal_v5"]
    lo, hi = c["observed_range"]
    if check.get("limit_only") and hi-lo < h["cold_band"]["window"]:
        # Offer several fixed readouts of an identical training-only fit.
        # Accept only a bounded change on overall, worst and fresh rows.
        # A transient can improve on the unadjusted clock while the
        # unadjusted clock itself already misses the parent's short-range
        # bound. Check the *same* candidate before and after the readout.
        pilot = None
        if "sysid" in h and "posterior" not in h and not _limit_safe(before, after):
            pilot = drift.score_projection(h, val, health_v29.readout(h, val["x"])[0])
        for gain in (1., .5, .25, .125):
            c["bridge"] = gain
            trial = drift.measure(child, val)
            recover = (pilot is not None and _limit_safe(pilot, trial)
                       and trial["rmse"] < after["rmse"]
                       and trial["worst_loss"] <= after["worst_loss"]+1.e-8
                       and trial.get("fresh_rmse", 0.) <= before.get("fresh_rmse", 0.)+2.)
            if (_limit_safe(before, trial) or recover) and _limit_safe(anchor, trial):
                check["bridge"] = gain
                return trial, check
        c.pop("bridge")
    return after, check


def _clock_review(parent, child, train, before, val):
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
