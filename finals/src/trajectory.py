"""Device-balanced wear inversion and local calibration of released training data."""
from copy import copy
import numpy as np

from evidence import TrainingSplit


def _monotone(q, y):
    """Pool adjacent reversals before inverting the training curve."""
    blocks = []
    for part in np.array_split(np.arange(len(q)), min(10, len(q)//2)):
        blocks.append([float(np.median(q[part])), float(np.median(y[part])), len(part)])
        while len(blocks) >= 2 and blocks[-2][0] >= blocks[-1][0]:
            x2, y2, m = blocks.pop()
            x1, y1, n = blocks.pop()
            blocks.append([(n*x1+m*x2)/(m+n), (n*y1+m*y2)/(m+n), n+m])
    return [k[:2] for k in blocks]


def fit_curves(train, groups, z):
    if not isinstance(train, TrainingSplit) or train.get("projected"):
        raise ValueError("unprojected training split required")
    if not 2 <= len(groups) <= 12 or min(map(len, groups)) < 16:
        return None
    # Within-device second differences estimate sensor noise without using
    # cross-device offsets or fitting the unknown sequence at inference.
    directions, scatter = [], []
    for g in groups:
        n = len(g)//5
        directions.append(np.median(z[g[-n:]], 0)-np.median(z[g[:n]], 0))
        d = np.diff(z[g], n=2, axis=0)
        scatter.append(d.T @ d/len(d))
    wear = np.median(directions, 0)
    cov = np.mean(scatter, 0)
    coeff = np.linalg.solve(cov + 1.e-4*np.diag(cov.diagonal().clip(1.e-8)), wear)
    norm = float(coeff @ wear)
    if not np.isfinite(norm) or norm < 1.e-8:
        return None
    coeff /= norm
    q = z @ coeff
    curves = [_monotone(q[g], train["y"][g]) for g in groups]
    if min(map(len, curves)) < 2:
        return None
    lengths = [float(np.ptp(train["y"][g])) for g in groups]
    return dict(weights=coeff.tolist(), maps=curves, spans=lengths, length=float(np.median(lengths)),
                half_iqr=float(.5*np.subtract(*np.quantile(lengths, [.75, .25]))))


def choose_alignment(head, train):
    """Decide once on the first accepted release. Never switch bank schemas."""
    if not isinstance(train, TrainingSplit) or not train.get("projected") or not train["new"].any():
        raise ValueError("released training rows required")
    mask = train["new"]
    # The fourth column is always the pre-routing anchor, independent
    # of the cold-only readout appended after all device curves.
    error = train["y"][mask]-train["x"][mask, 3]
    location = np.median(error)
    agreement = np.mean(np.sign(error) == np.sign(location))
    scale = 1.4826*np.median(abs(error-location))
    threshold = max(scale, head["fleet"]["curves"].get("half_iqr", 0.))
    strong = len(error) >= 4 and agreement >= .75 and abs(location) > threshold
    cautious = head["fleet"].get("mode") == "cautious"
    return dict(aligned=bool(not cautious or strong), location=float(location),
                agreement=float(agreement), threshold=float(threshold), n=len(error))


def project_curves(head, gas, default):
    from cold_start import _gas
    spec = head["fleet"]["curves"]
    q = _gas(head, gas) @ spec["weights"]
    curves = np.column_stack([np.interp(q, *np.asarray(m).T) for m in spec["maps"]])
    return np.where(gas.any(1)[:, None], curves, default[:, None])


def update(head, train, spec):
    if not isinstance(train, TrainingSplit) or not train.get("projected") or not train["new"].any():
        raise ValueError("released training rows required")
    x, y = train["x"][train["new"]], train["y"][train["new"]]
    n = len(y)
    life = head["fleet"]["curves"]["length"]
    ref = x[:, 2]
    mid = float(np.mean(y))
    center = float(np.median(x[:, 1]))
    spread = float(np.median(abs(x[:, 1]-center)))
    width = min(.018, max(.009, 2.*spread))
    # All offsets use the frozen reference. No previous short-term
    # forecast appears in a residual, a curve fit or a stored gain.
    limit = .25*life
    offsets = np.clip(np.median(y[:, None]-x[:, 4:4+head["trajectories"]], axis=0), -limit, limit)
    local = dict(mode="aligned", method=spec["method"], center=center, width=width,
                 level=float(np.median(x[:, 0])), mean=mid, n=n,
                 shift=float(np.clip(np.median(y-ref), -limit, limit)),
                 offsets=offsets.tolist(), gain=float(spec["strength"]))
    bank = head.get("bank", [])
    head.pop("outlook", None)
    if spec["method"] == "envelope" and n >= 4:
        # Spacing and support are measured from labels of the new
        # cohort alone. A consistent previous release supplies another clock.
        span = float(np.ptp(y)*(n+1)/(n-1.))
        if 1. <= span <= .4*life and spread <= .025:
            if bank and abs(center-bank[-1]["center"]) < width:
                stride = bank[-1]["mean"]-mid
                if .5*span <= stride <= 2.*span:
                    span = .7*stride+.3*span
            head["outlook"] = dict(span=span, target=max(0., mid-span))
            # A stationary reference can hide wear. Require agreement on
            # overprediction by both frozen readouts in this training slice.
            error = np.minimum(x[:, 2], x[:, 3])-y
            location = np.median(error)
            noise = 1.4826*np.median(abs(error-location))
            baseline = max(1., head["fleet"]["curves"].get("half_iqr", 0.))
            stalled = np.ptp(x[:, 0]) < np.ptp(y)
            if stalled and np.all(error > 0.) and location > max(noise, baseline):
                head["outlook"]["confidence"] = float(min(1., (location-noise)/baseline))
    head["bank"] = (bank+[local])[-4:]
    head["train"] = train["sha256"]


def read(head, x, persistent=False):
    split = head.get("cold_readout", False)
    if x.shape[1] != 4+head["trajectories"]+int(split):
        raise ValueError("trajectory projection width mismatch")
    if split:
        if not head.get("bank") and not persistent and not head.get("core_only"):
            return x[:, -1].copy()
        x = x[:, :-1]
    p, signature, ref, cold = x[:, :4].T
    result = cold.copy()
    life = head["fleet"]["curves"]["length"]
    bank = head.get("bank", [])
    for i, local in enumerate(bank):
        # Local interpolation in operating regime and remaining life.
        neighborhood = np.clip(2.-abs(signature-local["center"])/local["width"], 0., 1.)
        progress = local["level"]-p
        neighborhood *= np.clip(1.+progress/(.10*life), 0., 1.)
        neighborhood *= np.clip(2.-progress/(.27*life), 0., 1.)
        neighborhood *= np.clip(ref/(.15*life), 0., 1.)
        # Late-life thermal divergence may reverse sign. Prefer remaining
        # life proximity to thermal proximity in that region.
        late = np.clip(2.-ref/(.2*life), 0., 1.)*np.clip(2.-local["level"]/(.25*life), 0., 1.)
        neighborhood = np.maximum(neighborhood, late*np.clip(progress/(.1*life), 0., 1.))
        # Limit backward extrapolation when calibration is far from the
        # original range of signatures.
        disagreement = np.clip(abs(local["center"])/local["width"]-1., 0., 1.)
        neighborhood *= (1.-disagreement)+disagreement*np.clip(progress/(.12*life), 0., 1.)
        gain = local["gain"]*neighborhood
        # A curve's absolute level can transfer poorly. Align each device to
        # the newly released cohort before pooling its change in wear.
        aligned = np.median(x[:, 4:]+local["offsets"], axis=1)
        early = np.clip((local["mean"]/life-.2)/.3, 0., 1.)
        calibrated = .5*(aligned+ref+local["shift"])
        target = early*calibrated+(1.-early)*(ref+local["shift"]*np.clip(ref/(.11*life), 0., 1.))
        if not persistent and i == len(bank)-1 and head.get("outlook"):
            horizon = head["outlook"]
            distance = horizon["target"]-target
            target += .45*early*np.clip(distance, -horizon["span"], horizon["span"])
            if horizon.get("confidence"):
                # Replace the lost overlap only near a stationary reference.
                # The floor is a short-term readout, never a persistent shift.
                match = np.clip(2.-abs(signature-local["center"])/local["width"], 0., 1.)
                stuck = np.clip(1.-abs(progress)/horizon["span"], 0., 1.)
                matched = early*horizon["confidence"]*match*stuck
                gain = np.maximum(gain, local["gain"]*matched)

        result += gain*(target-result)
    return result.clip(0., head["max_rul"])


def _core(model):
    h = dict(model.meta["signal_v5"])
    h.pop("outlook", None)
    h.pop("scale_readout", None)
    if h.get("cold_readout") and not h.get("bank"):
        h["core_only"] = True
    view = copy(model)
    view.meta = dict(model.meta, signal_v5=h)
    return view


def review_update(parent, child, train, before, val):
    """Compare the real outputs and both cores. Do not fit to validation."""
    import drift
    head = child.meta["signal_v5"]
    new = train["new"]
    a = drift.measure(_core(parent), val)
    clean = _core(child)
    local = head["bank"][-1]
    power = local["gain"]
    # Errors on the previous cohort should not include the new forward prior.
    observed = train["x"][new]
    y = train["y"][new]
    error = y-read(parent.meta["signal_v5"], observed, persistent=True)
    for fraction in (1., .5, .25):
        local["gain"] = power*fraction
        after = drift.measure(child, val)
        b = drift.measure(clean, val)
        correction = y-read(head, observed, persistent=True)
        # The same parent and validation rows on both sides of each test.
        def safe(old, trial):
            return (trial["rmse"] <= 1.08*old["rmse"]
                    and trial["worst_loss"] <= 1.12*old["worst_loss"]
                    and trial.get("historic_rmse", 0.) <= 1.04*old.get("historic_rmse", 0.))
        stable = bool(safe(a, b) and safe(before, after))
        calibrated = np.mean(abs(correction)) <= np.mean(abs(error))
        recovery = b.get("fresh_rmse", b["rmse"]) < a.get("fresh_rmse", a["rmse"])
        ok = bool(stable and (calibrated or recovery or b["rmse"] < a["rmse"]))
        review = dict(passed=ok, validation=stable, reason="pass" if ok else
                      "validation" if not stable else "alignment", risk=None if ok else "alignment",
                      persistent_rmse=[a["rmse"], b["rmse"]], deployed_rmse=[before["rmse"], after["rmse"]],
                      train_mae=[float(np.mean(abs(v))) for v in (error,correction)], gain=local["gain"])
        if ok:
            break
    return after, review
