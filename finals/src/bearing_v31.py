"""IMS. Keep the spectral anchor, learn a release clock and recall old wear regimes."""
from copy import deepcopy
import numpy as np

from evidence import TrainingSplit

WIDTH = 131
UPDATE = {"A2": dict(method="track", recall=2., lead=1., shock=.20),
          "A0": dict(method="memory", recall=2.5, lead=.85, shock=.10),
          "A4": dict(method="pace", recall=.5, lead=1., shock=0.)}


def augment(raw, signature, x):
    # One FFT shared with the original readout. The extra 128 bands are
    # quantized the same way for cached rows, training and individual inference.
    level = np.log(np.maximum(1.e-9, x[:, 6]*x[:, 7]/np.maximum(x[:, 5], 1.e-9)))
    bands = np.rint(x[:, 8:]*8).clip(-128, 127)
    return np.column_stack((raw, signature, level, bands))


def anchor(h, x):
    return (x[:, 0]-h.get("forward_half", 0.)).clip(0., h["max_rul"])


def _spread(z):
    return float(np.ptp(np.quantile(z, [.25, .75])))


def describe(x, y):
    n = len(y)
    mu = x[:, 3:].mean(0)
    radius = np.square(x[:, 3:]-mu).sum(1)*(n/max(n-1, 1))**2
    # Leave-one-out distance to the centroid of this regime.
    spread = _spread(x[:, 1])
    span = float(np.ptp(y))*n/max(n-1, 1)
    level = x[:, 2]
    center = float(np.median(y))
    sigma = max(.002, _spread(level))
    # Estimate the ordering within a release from the causal RMS. Strong
    # reversals cannot turn a burst of damage into an increase in life.
    u = ((level-np.median(level))/sigma).clip(-3., 3.)
    slope = float(np.clip(u @ (y-center)/((u @ u+n)*max(span, 1.)), -.22, .05))
    return dict(n=n, center=center, span=span, sig=float(np.median(x[:, 1])),
                spread=spread, rms=float(np.median(level)), noise=sigma, slope=slope,
                centroid=mu.round(4).tolist(), radius=float(np.median(radius)),
                scale=max(1., _spread(radius)), gap=float(np.diff(np.sort(y)).max(initial=0.)))


def release(head, train):
    if not isinstance(train, TrainingSplit) or not train.get("projected") or not train["new"].any():
        raise ValueError("new projected B training rows required")
    mask = train["new"]
    x, y = train["x"][mask], train["y"][mask]
    last = describe(x, y)
    valid = (len(x) >= 12 and last["spread"] < .035 and
             0. < last["span"] <= .20*head["max_rul"] and last["gap"] <= .35*last["span"])
    # Reconstruct the stable curves from the train split, including unused
    # releases. Never read validation labels to estimate cohort parameters.
    labels = train.get("cohort")
    old = []
    if labels is not None and valid:
        groups = np.unique(labels[mask])
        for g in np.unique(labels):
            if g <= 0 or g in groups:
                continue
            rows = labels == g
            if rows.sum() < 12:
                continue
            part = describe(train["x"][rows], train["y"][rows])
            if abs(part["sig"]-last["sig"]) < .035 and part["spread"] < .035:
                old.append(part)
    centers = [row["center"] for row in old]+[last["center"]]
    span = last["span"]
    rate = float(np.median(-np.diff(centers))) if old else span
    coherent = not old or (.4*span <= rate <= 2.*span and centers[-2] > centers[-1])
    speed = .5*(span+rate) if coherent else 0.
    return old, last, speed, bool(valid and coherent)


def contrasts(old, last):
    """How much can raw spectral distance distinguish two wear regimes?"""
    if len(old) < 2:
        return None
    means = np.asarray([r["centroid"] for r in old])
    between = np.square(means-means[0]).sum(1)/np.array([r["scale"] for r in old])
    d = np.square(means-last["centroid"]).sum(1)
    strength = np.clip(between.max()-1.5, 0., 1.)*np.clip(2*d.min()/last["scale"]-1., 0., 1.)
    if strength == 0.:
        return None
    # Noise in the projection onto each pair of spectral centroids, using
    # their joint within-regime variance per band as an isotropic estimate.
    var = (np.array([r["radius"] for r in old])+last["radius"])/256.
    return dict(strength=float(strength), sd=np.maximum(1., 2*np.sqrt(d*var)).tolist())


def fit(parent, train, spec):
    if spec not in UPDATE.values():
        raise ValueError("invalid bearing action")
    import adaptation
    child = deepcopy(parent)
    h = child.meta["signal_v5"]
    old, last, speed, reliable = release(h, train)
    if not reliable:
        # Sparse, unordered or mixed releases have no identifiable velocity.
        # Make only the bounded residual proposal in that case.
        h.pop("clock_b", None)
        adaptation.calibrate("B", h, train, {"strength": .75})
        h["bank"][-1].pop("mix", None)
        return child
    h.pop("bank", None)
    h["clock_b"] = dict(old=old[-8:], last=last, speed=speed, spec=spec)
    h["clock_b"]["contrast"] = contrasts(old[-8:], last)
    h["train"] = train["sha256"]
    return child


def read(h, x, forward=True):
    if "clock_b" not in h:
        import adaptation
        return adaptation.predict("B", h, x)
    p = anchor(h, x)
    m = h["clock_b"]
    last = m["last"]
    # Distinguish the mounting gain from time-varying bearing damage.
    sig = (x[:, 1]-last["sig"])/max(.035, 3*last["spread"])
    active = np.abs(sig) < 6.
    if not active.any():
        return p
    out = estimate(m, x[active, 2], x[active, 3:], forward)
    p[active] += np.exp(-.5*sig[active]**2)*(out-p[active])
    return p.clip(0., h["max_rul"])


def estimate(m, level, bands, forward=True):
    last, spec, old = m["last"], m["spec"], m["old"]
    u = (level-last["rms"])/last["noise"]
    span = last["span"]
    advance = m.get("fraction", 1.)*spec["lead"]*m["speed"] if forward else 0.
    life = last["center"]-advance
    # Separate the short-horizon adjustment from the stored wear curve.
    slope = last["slope"]*(.35 if forward else 1.)-.015
    out = life+span*(slope*u.clip(-2., 2.)-spec["shock"]*((u-3.)/9.).clip(0., 1.))
    if old:
        distances, raw = [], []
        for c in old+[last]:
            r = np.square(bands-c["centroid"]).sum(1)
            raw.append(r)
            distances.append((r-c["radius"])/c["scale"])
        ds = np.column_stack(distances)
        nearest = ds[:, :-1].argmin(1)
        d = ds[np.arange(len(bands)), nearest]
        # A match needs both positive historical support and separation
        # from the newly observed spectrum. Novel signatures use the clock.
        w = np.clip(spec["recall"]-d, 0., 1.)*np.clip(ds[:, -1]-d-1., 0., 1.)
        # A large, sustained RMS separation provides a second way to
        # recognize a previous low-wear state despite a changing spectrum.
        prev = np.array([c["rms"] for c in old])[nearest]
        size = np.array([c["noise"] for c in old])[nearest]
        gap = (last["rms"]-prev)/last["noise"]
        back = np.clip(-u-3., 0., 1.)*np.clip(gap-3., 0., 1.)
        w = np.maximum(w, back*np.clip(3.-np.abs((level-prev)/size), 0., 1.))
        contrast = m.get("contrast")
        if contrast:
            picked = np.column_stack(raw)[np.arange(len(bands)), nearest]
            z = (raw[-1]-picked)/np.asarray(contrast["sd"])[nearest]
            agree = np.clip(2.-abs(u), 0., 1.)*np.clip(2.5-np.abs((level-prev)/size), 0., 1.)
            w = np.maximum(w, contrast["strength"]*np.clip(z, 0., 1.)*np.clip(3.-d, 0., 1.)*agree)
        restored = np.array([c["center"] for c in old])[nearest]
        out += w*(restored-out)
    return np.maximum(0., out)


def evidence(parent, train):
    h = parent.meta["signal_v5"]
    mask = train["new"]
    x, y = train["x"][mask], train["y"][mask]
    ref = y-anchor(h, x)
    delta = y-read(h, x)
    old, last, speed, ok = release(h, train)
    prior = h.get("clock_b", {}).get("last")
    shift = (last["rms"]-prior["rms"])/prior["noise"] if prior else 0.
    unit = max(1., last["span"])
    return dict(train_error=[float(np.median(ref)), float(np.mean(ref < 0.))],
                parent_error=[float(np.median(delta)), float(np.mean(delta < 0.))],
                outlook=float(np.median(delta)-speed),
                bearing=[len(old), int(ok), round(last["center"]/unit, 1),
                         round(speed/unit, 2), round(float(np.clip(shift, -10, 10)), 1),
                         round(last["slope"], 2)])


def review(parent, child, train, before, val):
    """Select one of three predefined readouts without a second fit."""
    clock = child.meta["signal_v5"].get("clock_b")
    if clock is not None:
        clock.pop("fraction", None)
    after, full = _check(parent, child, train, before, val)
    if clock is None or full["reason"] != "history":
        return after, full
    # A stale forecast can keep failing even when the new cohort is coherent.
    # Keep the same trained memory. Only shorten the forecast horizon and run
    # the entire safety review again. Never relax a budget to get a pass.
    for fraction in (.5, 0.):
        clock["fraction"] = fraction
        measured, result = _check(parent, child, train, before, val)
        if result["passed"]:
            result.update(fraction=fraction, rejected_full=full["reason"])
            return measured, result
    clock.pop("fraction")
    return after, full


def _check(parent, child, train, before, val):
    import drift
    import forward_gate
    a, b = [m.meta["signal_v5"] for m in (parent, child)]
    if "clock_b" not in b:
        after = drift.measure(child, val)
        review = forward_gate.assess("B", parent, child, train, before, after)
        # Never discard a fitted release clock on a sparse or mixed batch.
        if "clock_b" in a:
            review.update(validation=False, passed=False, reason="unreliable")
        return after, review
    x, y = val["x"], val["y"]
    pa, pb = read(a, x), read(b, x)
    after = drift.score_projection(b, val, pb)
    static = read(b, x, forward=False)
    groups = val.get("cohort", val["new"].astype(int))
    def check(mask):
        return [float(np.sqrt(np.mean((v[mask]-y[mask])**2))) for v in (pa, pb, static)]
    archive = [check(groups == g) for g in np.unique(groups) if g > 0 and not val["new"][groups == g].any()]
    latest = check(val["new"]) if val["new"].any() else None
    source = check(groups == 0) if (groups == 0).any() else None
    span = b["clock_b"]["last"]["span"]
    # A limit per earlier release, independent of the large source split.
    protected = all(new <= max(1.15*old, old+.85*span) for old, new, _ in archive)
    origin = not source or source[1] <= source[0]*1.01
    overall = after["rmse"] <= 1.02*before["rmse"]
    # Validate the long-term readout at the observed time. A forecast for
    # the next cohort cannot be expected to minimize error on the last one.
    recent = bool(latest and latest[2] <= max(.65*span, latest[0]) and
                  latest[1] <= max(1.45*span, latest[0]*1.05))
    forward = b["clock_b"]["last"]["center"]-b["clock_b"]["speed"]
    local = train["new"]
    ref = train["x"][local]
    pressure = [float(np.median(read(h, ref))-forward) for h in (a, b)]
    risk = abs(pressure[1]) <= abs(pressure[0])+.08*span
    valid = bool(origin and overall and protected and recent)
    reason = "source" if not origin or not overall else "history" if not protected else "latest" if not recent else "forecast" if not risk else "pass"
    return after, dict(validation=valid, passed=valid and bool(risk), reason=reason,
                       source=source, archive=archive, latest=latest, pressure=pressure, span=span)


def single(model, h, ref, signature, level, energy):
    # Cache only fitted centroids. Never retain a query or earlier prediction.
    import math
    m = h["clock_b"]
    last, spec = m["last"], m["spec"]
    gain = (signature-last["sig"])/max(.035, 3*last["spread"])
    if abs(gain) >= 6.:
        return ref
    u = (level-last["rms"])/last["noise"]
    out = last["center"]-m.get("fraction", 1.)*spec["lead"]*m["speed"]
    out += last["span"]*((.35*last["slope"]-.015)*min(2., max(-2., u))
                         -spec["shock"]*min(1., max(0., (u-3.)/9.)))
    if m["old"]:
        saved = getattr(model, "_bearing_centers", None)
        if saved is None or saved[0] is not m:
            rows = m["old"]+[last]
            saved = model._bearing_centers = (m, *(np.asarray([c[k] for c in rows])
                                                   for k in ("centroid", "radius", "scale")))
        _, centers, radius, scale = saved
        d = centers-np.rint(np.log(energy+1.e-12)*8).clip(-128, 127)
        raw = np.einsum("ij,ij->i", d, d)
        dist = (raw-radius)/scale
        i = int(dist[:-1].argmin())
        w = min(1., max(0., spec["recall"]-dist[i]))*min(1., max(0., dist[-1]-dist[i]-1.))
        prev = m["old"][i]
        gap = (last["rms"]-prev["rms"])/last["noise"]
        back = min(1., max(0., -u-3.))*min(1., max(0., gap-3.))
        w = max(w, back*min(1., max(0., 3.-abs((level-prev["rms"])/prev["noise"]))))
        contrast = m.get("contrast")
        if contrast:
            z = (raw[-1]-raw[i])/contrast["sd"][i]
            agree = min(1., max(0., 2.-abs(u)))*min(1., max(0., 2.5-abs((level-prev["rms"])/prev["noise"])))
            w = max(w, contrast["strength"]*min(1., max(0., z))*min(1., max(0., 3.-dist[i]))*agree)
        out += w*(prev["center"]-out)
    return min(h["max_rul"], max(0., ref+math.exp(-.5*gain*gain)*(max(0., out)-ref)))
