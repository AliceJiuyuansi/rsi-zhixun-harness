"""C cold readout. Frozen training statistics, single-flight decisions."""
import numpy as np

from evidence import TrainingSplit


def fit(h, train, groups, starter):
    """Estimate the duration of the unresolved part of a healthy trajectory."""
    if not isinstance(train, TrainingSplit) or train.get("projected"):
        raise ValueError("initial training split required")
    # For q = a + b exp(-rate * RUL), time from the start of life to
    # a rise of two residual standard deviations. Each engine votes once.
    _, b, rate, sigma, span = np.asarray(h["profiles"]).T
    window = np.log1p(2.*sigma*np.exp(rate*span)/b)/rate
    y = train["y"]
    # Estimate healthy-end underprediction from the upper quartile,
    # with a fleet-scale cap. A few erratic sensors cannot set the offset.
    offsets = [np.quantile((y[g]-starter[g])[y[g] >= .75*y[g].max()], .75) for g in groups]
    spread = max(h["scatter"], 1.)
    return dict(window=float(np.median(np.minimum(window, span))),
                offset=float(np.clip(np.median(offsets), -2.*spread, 2.*spread)))


def components(h, p):
    ref = h["cold_band"]
    spread = max(h["scatter"], 1.)
    phase, point, heat, novelty, base = p[:, 4], p[:, 5], p[:, 7], p[:, 8], p[:, 10]
    # An independent gas-path warning suffices. Do not require both.
    exposure = np.maximum(novelty, np.clip((heat-1.)/3., 0., 1.))
    weight = exposure*np.clip((phase-.75)/.2, 0., 1.)*(p[:, 6] > 0.)
    # The frozen starter underpredicts at high RUL. Transfer only a bounded
    # part of its disagreement after correcting its training-set offset.
    gap = np.clip(point+ref["offset"]*phase**2-base, -spread, spread)
    # A negative normalized wear reading cannot identify zero age.
    # Interpolate toward the midpoint of the unresolved window, softened
    # if the independent forecast already suggests a longer life.
    censored = np.clip(-p[:, 1]/max(h["noise"], .001), 0., 1.)
    window = ref["window"]
    reserve = censored*np.clip(window-gap, 0., 2.*window)
    # Discount high forecasts only to the extent that the second expert
    # corroborates them as high. As wear becomes identifiable, the extra
    # uncertainty term decays even if the engine still looks unfamiliar.
    snr = np.maximum(0., p[:, 1])/max(h["noise"], .001)
    uncertainty = p[:, 3]*np.exp(-.5*(snr/2.)**2)*np.clip(-gap/(.25*spread), 0., 1.)
    correction = weight*np.clip(.25*(gap-reserve-uncertainty), -spread, spread)
    return np.where(p[:, 6], np.clip(base+correction, 0., h["max_rul"]), point), weight, censored


def audit(h, train):
    """Compare the frozen readouts only after labels enter the training stream."""
    if not isinstance(train, TrainingSplit):
        raise ValueError("training split required")
    if not train.get("projected") or "posterior" in h:
        return None
    mask = train["new"] & (train["x"][:, 6] > 0.)
    if not mask.any():
        return None
    p, y = train["x"][mask], train["y"][mask]
    pred, weight, censored = components(h, p)
    ref = p[:, 10]
    active = weight > 0.
    return dict(n=len(y), active=int(active.sum()), censored=int((active & (censored > 0.)).sum()),
                lower=int((pred < ref-1.e-7).sum()), higher=int((pred > ref+1.e-7).sum()),
                mean_change=float(np.mean(pred-ref)),
                bias=[float(np.mean(z-y)) for z in (ref, pred)],
                rmse=[float(np.sqrt(np.mean((z-y)**2))) for z in (ref, pred)])
