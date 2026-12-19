"""Frozen readout, transport uncertainty and bounded train-only local corrections."""
import numpy as np


def fit_support(gas, inverse):
    """Whiten gas residuals orthogonal to the leading shared direction."""
    from c_inverse import _decode
    beta = _decode(inverse["data"])[0]
    residual = gas[:, 26:] - gas[:, :26] @ beta
    mean, scale = residual.mean(0), residual.std(0).clip(1e-9)
    z = (residual-mean)/scale
    _, s, vt = np.linalg.svd(z, full_matrices=False)
    transform = vt[1:].T / (s[1:]/np.sqrt(len(z))).clip(1e-6)
    radius = np.quantile(np.linalg.norm(z @ transform, axis=1), .80)
    return dict(mean=mean.tolist(), scale=scale.tolist(), transform=transform.tolist(),
                radius=max(float(radius), 1e-6))


def transport(head, gas, estimate, prior):
    """Single-flight distance. Never derive a statistic from neighbouring queries."""
    from c_inverse import _decode
    support = head["support"]
    valid = gas.any(axis=1) & (estimate > 30)
    if not valid.any():
        return estimate
    x = gas[valid]
    beta = _decode(head["inverse_c"]["data"])[0]
    z = (x[:, 26:] - x[:, :26] @ beta - support["mean"])/support["scale"]
    distance = np.linalg.norm(z @ support["transform"], axis=1)
    weight = .25*np.clip(distance/support["radius"]-1, 0, 1)
    p = estimate[valid]
    out = estimate.copy()
    out[valid] += weight*np.clip((p-30)/15, 0, 1)*(prior[valid]-p)
    return out.clip(0, head["max_rul"])


def reference(head, p):
    # The forward bias persists after every local fit and is applied exactly once.
    return np.clip(p-head.get("forward_half", 0.), 0, head["max_rul"])


def summary(head, train):
    from evidence import TrainingSplit
    if not isinstance(train, TrainingSplit) or not train["projected"] or not train["new"].any():
        raise ValueError("new training projections required")
    mask = train["new"]
    p, signature = train["x"][mask, :2].T
    y = train["y"][mask]
    p = reference(head, p)
    center, level = np.median(signature), np.median(p)
    return dict(center=float(center), level=float(level), spread=float(np.median(abs(signature-center))),
                mad=float(np.median(abs(p-level))), residual=float(np.median(y-p)),
                over=float(np.mean(p > y)), median=float(np.median(y)),
                span=float(2*(np.quantile(y, .75)-np.quantile(y, .25))), q25=float(np.quantile(y, .25)), count=len(y))


def calibrate(task, head, train, spec):
    if task == "C" and head.get("trajectories"):
        from trajectory import choose_alignment, update
        if "alignment" not in head:
            head["alignment"] = choose_alignment(head, train)
        if head["alignment"]["aligned"]:
            return update(head, train, spec)
        # Rolling calibration needs just the four immutable base columns.
        from evidence import TrainingSplit
        train = TrainingSplit(train, x=train["x"][:, :4])
    # Drop both readouts before any fitting, including a switch to blend/pace.
    head.pop("bridge", None)
    head.pop("glide", None)
    head.pop("velocity", None)
    stats = summary(head, train)
    engine = task == "C"
    power = spec["strength"]
    limit = .32*head["max_rul"]
    spread = stats["spread"]
    local = dict(center=stats["center"], level=stats["level"],
                 width=float(np.clip(spread, .006, .025)) if engine else max(.035, 3*spread),
                 radius=max((.5 if engine else .14)*head["max_rul"], 2.5*stats["mad"]),
                 offset=float(power*np.clip(stats["residual"], -limit, limit)))
    if engine:
        local["method"] = spec["method"]
        envelope = spec["method"] in ("envelope", "window", "glide") and stats["count"] >= 4
        if envelope and head.get("plateau"):
            from wear import window
            previous = (head.get("bank") or [None])[-1]
            if window(head, train, stats, power):
                if previous and head.get("fleet") and spec["method"] == "envelope":
                    from kinetics import transport
                    transport(head, train, previous)
                if spec["method"] == "glide":
                    import routing
                    routing.calibrate(head, train)
                elif head.get("fleet") and len(head["bank"]) == 1:
                    import fleet
                    if spec["method"] == "envelope":
                        fleet.arrival(head, train)
                    else:
                        head["bank"][-1]["method"] = "window"
                return
        local["offset"] = float(np.clip(local["offset"], -10 if envelope else -5, 5))
        # A full upward correction is evidence against a one-sided ceiling.
        if envelope and stats["residual"] < 5:
            local["upper"] = stats["q25"]
        # Estimate a cohort span from training labels alone. No row index,
        # future observations, validation labels or persistent sample identifiers.
        # Even a weak shift can leave a large systematic high bias. Allow
        # a localized forecast only with enough consistent training evidence.
        persistent = (spec["method"] == "shift" and stats["count"] >= 4
                      and stats["over"] >= .9 and stats["residual"] < -10)
        # At saturation the median bias can flip sign across small samples.
        # Require some overestimates before acting on mixed evidence.
        mixed = (envelope and stats["level"] > 58 and stats["residual"] < 5
                 and stats["over"] >= .25)
        if ((envelope or persistent) and "healthy_q98" in head and stats["level"] > 45
                and (stats["residual"] < 0 or mixed) and 1 <= stats["span"] <= 24
                and spread <= .015):
            local.update(forecast=max(0., stats["median"]-stats["span"]), width=.0065)
            if envelope and head.get("consensus") and stats["residual"] < 0 and stats["over"] >= .75:
                local["downstream"] = max(0., stats["median"] - 1.35*stats["span"])
        if head.get("revision") and envelope:
            count = stats["count"]
            mass = head.get("mass", 0)+count
            head["mass"] = mass
            span = stats["span"]
            if 1 <= span <= 24 and stats["level"] > 45 and spread < .025:
                local["fade"] = 4/(4+mass) if head["gradual"] else 0.
                if head["signed"]:
                    local.pop("downstream", None)
                    residual, over = current_error(head, train)
                    signed = count/(count+2)*np.clip(residual, -1.5*span, 1.5*span)
                    local.update(signed=float(signed), target=max(0., stats["median"]-1.45*span),
                                 current_error=residual, current_over=over,
                                 mix_residual=.5*min(1., (4/mass)**2)*min(1., (.04-spread)/.02))
        if spec["method"] in ("blend", "pace"):
            # One selected readout. Fit on the actual parent, with no future queries.
            residual, over = current_error(head, train)
            span = stats["span"]
            mass = head.get("mass", 0)+stats["count"]
            head["mass"] = mass
            local.update(mode=spec["method"], current_error=residual, current_over=over,
                         fade=spec["cold"]*min(1., 4/mass), history=spec["history"],
                         signed=float(np.clip(residual*power, -10., 10.)),
                         width=max(.008, min(.026, 2*spread)))
            if spec["method"] == "pace" and 1 <= span <= 24:
                local["forecast"] = max(0., stats["median"]-1.55*span)
        if envelope and stats["level"] < .5*head["max_rul"] and head.get("consensus"):
            residual, over = current_error(head, train)
            # Maintain the parent away from the affected lower-life neighbourhood.
            local.update(mode="local", current_error=residual, current_over=over,
                         fade=0., history=1., signed=float(np.clip(residual*.55, -4., 4.)))
            local.pop("forecast", None)
        # Retain a bounded, decaying correction only outside the new neighbourhood.
        head["bank"] = (head.get("bank", []) + [local])[-4:]
    else:
        # Estimate the next cohort only from the newly released training
        # targets. Suppress extrapolation on short or heterogeneous batches.
        life = head["max_rul"]
        if (stats["count"] >= 24 and 0 < stats["span"] <= .16*life
                and spread <= .035 and stats["level"] > 0):
            local.update(radius=max(.22*life, 2.5*stats["mad"]),
                         target=max(0., stats["median"]-.7*stats["span"]),
                         mix=.65*min(1., stats["level"]/(.08*life)))
        head["bank"] = [local]
    head["train"] = train["sha256"]


def cold_consensus(head, p, signature, thermal, initial):
    """Disagreement between thermal and gas estimates gates a bounded MLP correction."""
    lift = predict("C", dict(head, trajectories=0), np.column_stack((p, signature))) - p
    weight = np.clip((thermal-p)/2, 0, 1)*np.clip((p-42)/16, 0, 1)
    weight *= np.clip((.006-signature)/.01, 0, 1)
    if head.get("transfer_bias"):
        weight *= np.clip((initial-30)/15, 0, 1)
        boost = .6*np.clip((thermal-initial-10)/10, 0, 1)
        return (p + .45*weight*np.clip(initial-p, -32, 0) + boost*(1-weight)*lift).clip(0, head["max_rul"])
    return (p + .35*weight*np.clip(initial-p, -32, 0) + .4*(1-weight)*lift).clip(0, head["max_rul"])


def predict(task, head, projection):
    if task == "C" and head.get("scale_readout"):
        from cohort import apply_scale
        core = head.copy()
        core.pop("scale_readout")
        return apply_scale(head, projection, predict(task, core, projection))
    if task == "C" and head.get("trajectories"):
        if head.get("alignment", {}).get("aligned", True):
            from trajectory import read
            return read(head, projection)
        projection = projection[:, :4]
    if task == "C" and projection.shape[1] == 4:
        # Only the unadapted readout uses the robust cold estimate. Recursive
        # evaluations in the fitted bank retain the original window baseline.
        if not head.get("bank"):
            return projection[:, 3].copy()
        if head.get("fleet"):
            import fleet
            original = predict(task, head, projection[:, :3])
            if "glide" in head:
                import routing
                original = routing.glide(dict(head["bank"][-1], glide=head["glide"]), projection, original)
            elif head.get("bridge") and len(head["bank"]) == 1:
                original = fleet.adjust(head, projection, original)
            elif head.get("velocity"):
                from kinetics import advance
                original = advance(head, projection, original).clip(0., head["max_rul"])
            return fleet.retain(head, projection, original)
        projection = projection[:, :3]
    raw, signature = projection[:, :2].T
    p = reference(head, raw)
    if task == "C" and "healthy_q98" in head and not head.get("bank"):
        if projection.shape[1] == 3:
            return projection[:, 2].copy()
        # Sensor inversion saturates at high health. A bounded train-tail
        # estimate is used only until local evidence has been accepted.
        weight = np.clip((p-56)/9, 0, 1)*np.clip((72-p)/6, 0, 1)
        weight *= np.clip((.003-signature)/.012, 0, 1)
        weight *= np.clip((signature+.045)/.015, 0, 1)
        return p + weight*np.clip(head["healthy_q98"]-p, 0, 10)
    if task == "C" and head.get("bank") and "mode" in head["bank"][-1]:
        latest = head["bank"][-1]
        older = dict(head, bank=head["bank"][:-1])
        parent = predict(task, older, projection)
        if latest["mode"] == "window":
            from wear import adjust
            return adjust(projection, parent, latest).clip(0, head["max_rul"])
        fresh = p + latest["fade"]*(projection[:, 2]-p)
        proposal = fresh + latest["history"]*(parent-fresh) + latest["signed"]
        if "forecast" in latest:
            move = np.clip(latest["forecast"]-proposal, -18., 8.)
            proposal += .85*move
        weight = np.clip(2.-abs(signature-latest["center"])/latest["width"], 0, 1)
        weight *= np.clip(2.-abs(p-latest["level"])/18, 0, 1)*np.clip(p/20, 0, 1)
        out = parent + weight*np.clip(proposal-parent, -20., 10.)
        return out.clip(0, head["max_rul"])
    delta = 0.
    bank = head.get("bank", [])
    if any(row.get("mode") == "window" for row in bank):
        # A shift after an accepted window starts at the actual parent.
        # Older projections have different schemas and cannot be replayed
        # as simple Gaussian shifts.
        delta = predict(task, dict(head, bank=bank[:-1]), projection)-p
        bank = bank[-1:]
    for local in bank:
        distance = np.abs(signature-local["center"])/local["width"]
        shift = local["offset"]
        if task == "B" and "mix" in local:
            shift = shift + local["mix"]*(local["target"]-p-shift)
        if task == "C":
            distance = np.maximum(distance-1., 0.)
            fade = np.clip((p-20)/18, 0, 1)
            shift = np.maximum(shift, -5-5*fade)
            if "upper" in local:
                limit = -np.clip(p-local["upper"], 0, 10)
                shift += fade*np.minimum(limit-shift, 0.)
            if "forecast" in local:
                projected = np.clip(local["forecast"]-p, -12, 0)
                shift += .9*np.clip((p-26)/17, 0, 1)*np.minimum(projected-shift, 0.)
        k = np.exp(-.5*(distance**2 + ((p-local["level"])/max(local["radius"], 1e-9))**2))
        if task == "C":
            k *= np.clip(p/18, 0, 1)
        delta = .5*(1-k)*delta + k*shift
    out = p + delta
    # Only the latest release may extend the correction beyond the core.
    latest = head.get("bank", [])[-1] if head.get("bank") else {}
    if task == "C" and "downstream" in latest:
        gap = latest["center"] - signature
        d = np.maximum(abs(gap)/.016 - 1, 0)
        k = np.clip((gap-.004)/.008, 0, 1)*np.exp(-.5*(d*d+((p-latest["level"])/18)**2))
        out += .9*k*np.clip(latest["downstream"]-out, -9, 0)
    if task == "C" and "fade" in latest and "mode" not in latest:
        out = local_forecast(head, projection, out, latest)
    return out.clip(0, head["max_rul"])


def describe(stats):
    return [stats[k] for k in ("level", "span", "center", "spread")]


def fit_transfer(z, gas, y, head):
    """Cross-fit thermal readout residuals within the initial training split.

    The pooled operating-condition transforms are frozen. Increasing training
    targets separate complete trajectories, never used during inference.
    """
    from c_inverse import _decode
    sections = np.split(np.arange(len(y)), np.flatnonzero(np.diff(y) > 0)+1)
    if not 3 <= len(sections) <= 12 or min(map(len, sections)) < 16:
        return None
    errors = np.zeros_like(y, dtype=float)
    for held in sections:
        train = np.setdiff1d(np.arange(len(y)), held)
        x = (z-z[train].mean(0))/z[train].std(0).clip(1e-9)
        u = x[train]
        delta = x.clip(u.min(0), u.max(0))[:, None, :] - u
        kernel = np.exp(-head["spec"]["gamma"]*delta**2) @ [.75, .25]
        mean = y[train].mean()
        coef = np.linalg.solve(kernel[train]+.1*np.eye(len(train)), y[train]-mean)
        errors[held] = y[held] - (kernel[held] @ coef + mean)
    # Penalize strongly. Only the gas deviations orthogonal to common wear
    # are used to estimate systematic transfer error.
    support = head["support"]
    beta = _decode(head["inverse_c"]["data"])[0]
    x = (gas[:, 26:]-gas[:, :26] @ beta-support["mean"])/support["scale"]
    transform = np.asarray(support["transform"])
    features = x @ transform
    coef = np.linalg.solve(features.T @ features+5*len(y)*np.eye(features.shape[1]),
                           features.T @ (errors-errors.mean()))
    return dict(folds=len(sections), knee=float(np.quantile(y, .75)),
                weights=(transform @ coef).tolist())


def transfer_bias(head, gas, p):
    from c_inverse import _decode
    support = head["support"]
    beta = _decode(head["inverse_c"]["data"])[0]
    x = (gas[:, 26:]-gas[:, :26] @ beta-support["mean"])/support["scale"]
    delta = np.clip(x @ head["transfer_bias"]["weights"], -12., 12.)
    # At the healthy plateau transfer residuals can have opposite signs
    # across machines. Fade the correction before the training upper quartile.
    taper = np.clip((head["transfer_bias"]["knee"]-p)/18, 0, 1)
    return np.where(gas.any(axis=1), delta*np.clip((p-40)/16, 0, 1)*taper, 0.)


def current_error(head, train):
    """The parent already includes every previously accepted correction."""
    from evidence import TrainingSplit
    if not isinstance(train, TrainingSplit) or not train["projected"] or not train["new"].any():
        raise ValueError("current error requires new training samples")
    m = train["new"]
    error = train["y"][m] - predict("C", head, train["x"][m])
    return float(np.median(error)), float(np.mean(error < 0))


def local_forecast(head, projection, out, latest):
    p, signature, cold = projection.T
    decay = latest["fade"]
    amplitude = np.clip((p-38)/12, 0, 1)*np.clip((latest["level"]-45)/10, 0, 1)
    if "signed" not in latest:
        return out + amplitude*decay*(cold-p)
    # Thermal similarity determines locality only. The forecast may move
    # in either direction, at either side of the observed signature.
    center = latest["center"]
    near = np.clip(2-np.abs(signature-center)/.018, 0, 1)
    near *= np.clip(1+np.minimum(0., np.sign(center)*signature)/.012, 0, 1)
    near *= np.clip(2-np.abs(p-latest["level"])/22, 0, 1)
    base = p+decay*(cold-p)
    forecast = latest["target"]+.25*(base-latest["level"]+latest["signed"])
    moved = out+latest["mix_residual"]*np.clip(forecast-out, -16., 10.)
    return out+amplitude*near*(moved-out)
