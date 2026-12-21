"""Observable strategy evidence for C. No prediction-batch state or future labels."""
import numpy as np

from evidence import TrainingSplit
from life_state import sections


def _summary(entries):
    return [round(float(v), 3) for v in entries]


def evidence(parent, train, control):
    if not isinstance(train, TrainingSplit):
        raise ValueError("training observations required")
    x, y = train["x"], train["y"]
    if not train.get("projected"):
        if x.shape[1] != 257:
            return
        # Compare the directional lag to the fast variation within each
        # source, giving short and long trajectories equal votes.
        legs = x[:, 85:219].reshape(-1, 2, 67)
        lag = legs[:, 0, 55:]-legs[:, 1, 55:]
        ratios, coherences = [], []
        for g in sections(y):
            if len(g) < 6 or np.ptp(y[g]) <= 0.:
                continue
            early = g[y[g] >= .5*y[g].max()]
            if len(early) < 3:
                continue
            d = lag[early]
            scale = np.linalg.norm(d.std(0))
            ratios.append(np.linalg.norm(np.diff(d, axis=0).std(0))/max(scale, 1.e-10))
            # Correlation of ascent/descent contrast with normalized life.
            age = y[early]-y[early].mean()
            power = np.linalg.norm(age)*np.linalg.norm(d-d.mean(0))
            coherences.append(np.linalg.norm(age@(d-d.mean(0)))/max(power, 1.e-10))
        if ratios:
            control["lag"] = _summary([np.mean(ratios), np.std(ratios),
                                       np.mean(coherences), np.std(coherences)])
        return
    h = parent.meta["signal_v5"]
    if "response38" in h:
        control["model"] = "clock"
    mask = train["new"] & (x[:, 6] > 0.)
    if "posterior" in h or mask.sum() < 3:
        return
    p, y = x[mask], y[mask]
    span, noise = max(1., h["typical"]), max(.001, h["noise"])
    # A causal check on the fresh labels. Predict the last wear observation
    # from the previous offsets, using the fleet rate and a device rate.
    order = np.argsort(-y, kind="stable")
    p, y = p[order], y[order]
    gaps = -np.diff(y)
    stride = max(1., float(gaps.mean()))
    rates = h["kappa"]/np.array([span, max(1., y.max()+stride)])
    offset = (p[:, 1]-np.exp(-rates[:, None]*y))/noise
    surprise = np.abs(offset[:, -1]-offset[:, :-1].mean(axis=1))
    # The launch strategy cannot know the new device. On its first
    # release, distinguish an actual sustained error from random noise.
    level = "short" if y.max() < .65*span else "open"
    sampling = "dense" if gaps.std() <= .1*stride else "sparse"
    control["regime38"] = [level, sampling, control["bias"]]
    control["speed"] = _summary([y.max()/span, np.ptp(y)/span, gaps.std()/stride,
                                 np.max(gaps)/stride, *surprise,
                                 np.std(p[:, 1]-p[:, 12])/noise])
