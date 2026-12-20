"""C only. A one-sided age allowance before the first accepted update."""
import numpy as np

import cold_v27
from evidence import TrainingSplit


def _ramp(z):
    return np.clip(z, 0., 1.)


def components(h, p):
    """Return the cold estimate, frozen comparator and per-row risk channels."""
    reference, exposure, negative = cold_v27.components(h, p)
    band = h["cold_band"]
    spread = max(h["scatter"], 1.)
    snr = p[:, 1]/max(h["noise"], .001)
    weak = np.exp(-.5*(np.maximum(snr, 0.)/2.)**2)
    # Positive gap means the bias-adjusted starter expects more life.
    gap = (p[:, 5]+band["offset"]*p[:, 4]**2-p[:, 10])/spread
    # A small negative measurement is ambiguous. Seek corroboration from
    # the starter. Beyond one noise unit allow independent evidence too.
    wear = np.maximum(negative*_ramp(.5-4.*gap), _ramp(-snr-1.))
    # A hot gas path or an estimate near a full training lifetime can
    # independently justify reserving some age even with a positive gap.
    # Once the wear reading is resolved, heat alone is insufficient.
    heat = weak*_ramp((p[:, 7]-5.)/3.)*_ramp(3.-snr)
    high = weak*_ramp(.5+(reference-h["typical"])/spread)
    # Count correlated warnings only once. If both forecasts already
    # suggest shorter life, allow up to a second copy of the previous cut.
    cap = .5*np.clip(p[:, 3], 0., band["window"])
    reserve = cap*exposure*np.maximum(np.maximum(wear, heat), high)
    agreement = np.maximum(0., p[:, 10]-reference)*weak*_ramp(-4.*gap)
    extra = np.minimum(cap, np.maximum(reserve, agreement))
    result = np.where(exposure > 0., np.maximum(0., reference-extra), reference)
    return result, reference, (exposure, negative, wear, heat, high, agreement)


def audit(h, train):
    """Paired diagnosis only on newly available training labels."""
    if not isinstance(train, TrainingSplit):
        raise ValueError("training split required")
    if not train.get("projected") or "posterior" in h:
        return None
    mask = train["new"] & (train["x"][:, 6] > 0.)
    if not mask.any():
        return None
    p, y = train["x"][mask], train["y"][mask]
    pred, ref, channels = components(h, p)
    weight, negative, *risks = channels
    changed = pred < ref-1.e-7
    names = ("wear", "heat", "high", "agreement")
    return dict(pair=[27, 28], n=len(y), active=int((weight > 0.).sum()),
                censored=int(((weight > 0.) & (negative > 0.)).sum()),
                lower=int(changed.sum()), higher=int((pred > ref+1.e-7).sum()),
                signals={k: int((changed & (v > 1.e-7)).sum()) for k, v in zip(names, risks, strict=True)},
                mean_change=float(np.mean(pred-ref)), max_cut=float(np.max(ref-pred)),
                bias=[float(np.mean(z-y)) for z in (ref, pred)],
                rmse=[float(np.sqrt(np.mean((z-y)**2))) for z in (ref, pred)])
