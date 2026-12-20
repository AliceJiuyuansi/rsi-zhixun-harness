"""Connect per-flight dynamics to the initial prediction only."""
import numpy as np
import health_v29
from evidence import TrainingSplit


def fit(train, groups):
    if not isinstance(train, TrainingSplit) or train.get("projected"):
        raise ValueError("initial training rows required")
    import sysid_v30
    return sysid_v30.fit(train["x"][:, 219:255], train["y"], groups)


def extend(h, p, x):
    import sysid_v30
    if x.shape[1] not in (220+sysid_v30.WIDTH, 221+sysid_v30.WIDTH):
        raise ValueError("missing dynamic state")
    extra = sysid_v30.predict(h["sysid"], x[:, 219:255])
    if extra.shape != (len(p), 3) or not np.isfinite(extra).all():
        raise ValueError("invalid dynamic readout")
    return np.column_stack((p, extra))


def cold(h, p):
    ref = health_v29.readout(h, p)[0]
    if "sysid" not in h:
        return ref
    import sysid_v30
    # Without three independent wear curves the device prior has no
    # majority. Preserve the paired reference in that case.
    if len(h["profiles"]) < 3:
        return ref
    out = sysid_v30.fuse(h, p, ref.copy())
    # Once wear reaches the resolution criterion of the long clock,
    # avoid adding life on the strength of a transient alone. Taper
    # over the last noise standard deviation instead of a hard switch.
    snr = p[:, 1]/max(.001, h["noise"])
    extra = np.maximum(0., out-ref)*np.clip(snr-5., 0., 1.)
    return np.where(p[:, 6], np.clip(out-extra, 0., h["max_rul"]), ref)


def audit(h, train):
    if not isinstance(train, TrainingSplit):
        raise ValueError("training split required")
    if "sysid" not in h:
        return health_v29.audit(h, train)
    if not train.get("projected") or "posterior" in h:
        return None
    mask = train["new"] & (train["x"][:, 6] > 0.)
    if not mask.any():
        return None
    p, y = train["x"][mask], train["y"][mask]
    ref, actual = health_v29.readout(h, p)[0], cold(h, p)
    change = actual-ref
    return dict(pair=[29, 30], action=["pulse", "dynamic"], n=len(y),
                active=int((abs(change) > 1.e-7).sum()),
                lower=int((change < -1.e-7).sum()), higher=int((change > 1.e-7).sum()),
                mean_change=float(change.mean()), max_cut=float(max(0., -change.min())),
                bias=[float(np.mean(z-y)) for z in (ref, actual)],
                rmse=[float(np.sqrt(np.mean((z-y)**2))) for z in (ref, actual)])
