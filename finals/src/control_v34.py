"""Compact pre-decision evidence shared by the training simulator and live C."""
import numpy as np

from evidence import TrainingSplit


def rounded(values):
    return [round(float(v), 2) for v in values]


def audit(parent, train):
    if not train.get("projected"):
        return None
    h = parent.meta["signal_v5"]
    if "posterior" in h or not np.any(train["new"] & (train["x"][:, 6] > 0.)):
        return None
    import device_state as ds
    if h["spec"].get("lifetime"):
        return ds.life.audit(h, train)
    return ds.response_v30.audit(h, train)


def state(parent, train, metrics, fleet, check=None, *, residual=None):
    """Only summarize what is already observable before the proposed action."""
    if not isinstance(train, TrainingSplit):
        raise ValueError("train evidence required")
    x = train["x"]
    if not train.get("projected"):
        # Cross-channel spread and dynamic mismatch. No query or validation
        # features are made available to the cold selector.
        import life_state
        groups = life_state.sections(train["y"])
        spans = np.array([np.ptp(train["y"][g]) for g in groups])
        skew = (spans.mean()-np.median(spans))/max(1., spans.std())
        curves = x[:, 219:255].reshape(-1, 3, 12)
        dynamic = np.median(np.linalg.norm(curves[:, 0]-curves[:, 1], axis=1))
        pressure = np.std(x[:, 255])
        # Scaled to retain meaningful resolution in short prompts.
        return dict(fleet=rounded(fleet), span_skew=round(float(skew), 2),
                    gas=rounded([dynamic*100, pressure*100]), parent=round(metrics["rmse"], 2))
    import device_state as ds
    h = parent.meta["signal_v5"]
    mask = train["new"] & (x[:, 6] > 0.)
    p, y = x[mask], train["y"][mask]
    if not len(p):
        return dict(state=[0], bias="unknown")
    if residual is None:
        residual = y-ds.predict(h, p)
    med = float(np.median(residual))
    mad = float(np.median(abs(residual-med)))
    frac = float(np.mean(residual > 0.))
    result = dict(model=h["spec"].get("engine", "lifetime"),
                  prior=h.get("renew_method") or ("carry" if h.get("carry") else
                                                   "clock" if "posterior" in h else "cold"),
                  bias="mixed" if .25 < frac < .75 else "under" if frac >= .75 else "over",
                  state=rounded(fleet),
                  # Signed error, uncertainty, gas-path conflict, thermal path.
                  error=rounded([residual.mean(), mad, np.sqrt(np.mean(residual**2))]),
                  gas=rounded([np.median(p[:, 3]), np.ptp(p[:, 4]), np.mean(p[:, 7]),
                               np.ptp(p[:, 7]), np.std(p[:, 9])]),
                  check=rounded([metrics.get(k, metrics["rmse"]) for k in
                                 ("fresh_rmse", "historic_rmse", "worst_loss")]))
    if "engine" in h:
        result["expert"] = rounded([p[:, 18].mean(), p[:, 19].mean(), p[:, 18].std()])
    if check is not None:
        result["cold_rmse"] = rounded(check["rmse"])
        result["cold_bias"] = rounded(check["bias"])
    if "innovation" in h:
        result["shift"] = rounded([p[:, 17].mean(), p[:, 17].std(),
                                   np.median(np.ptp(p[:, 14:17], axis=1))])
    return result


def rejection(result, outcome):
    review = result.get("review", {})
    record = dict(reason=review.get("reason") or outcome)
    if "forward_rmse" in review:
        record["forward"] = rounded(review["forward_rmse"])
    if "gain" in result:
        record["gain_pct"] = round(float(result["gain"])*100, 2)
    for k in ("carry", "frontier", "recovered", "temporary", "deployed_safe", "reference_passed"):
        if k in review:
            record[k] = bool(review[k])
    return record
