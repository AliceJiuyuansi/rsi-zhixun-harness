"""Chronological IMS prototypes for the initial spectral fit only."""
import numpy as np

from evidence import TrainingSplit


def _prototypes(x, y, count):
    """One actual observation per short interval, preserving boundary support."""
    # Match the three health coordinates used by the IMS tail correction.
    # All normalization is local to this side of the forward probe.
    health = np.column_stack((x[:, 6]*x[:, 7]/np.maximum(x[:, 5], 1.e-9),
                              x[:, 2], x[:, 0]))
    z = np.log(np.maximum(health, 1.e-9))
    z = (z-z.mean(0))/z.std(0).clip(1.e-9)
    edge = np.arange(count+1)*len(y)//count
    sizes = np.diff(edge)
    starts = edge[:-1]
    centers = np.add.reduceat(z, starts, axis=0)/sizes[:, None]
    distance = np.square(z-np.repeat(centers, sizes, axis=0)).sum(1)
    # The point nearest to the mean minimizes summed squared distances to
    # all points in the interval. Use the first minimum to break ties.
    block = starts[:, None] + np.arange(sizes.max())
    valid = block < edge[1:, None]
    cost = np.where(valid, distance[np.minimum(block, len(y)-1)], np.inf)
    chosen = starts + cost.argmin(1)
    chosen[0], chosen[-1] = 0, len(y)-1
    # Keep the usable RUL range even if the source chronology is irregular.
    for index in (y.argmax(), y.argmin()):
        if index not in chosen:
            free = np.flatnonzero((chosen != 0) & (chosen != len(y)-1)
                                  & (chosen != y.argmax()) & (chosen != y.argmin()))
            slot = free[np.abs(chosen[free]-index).argmin()]
            chosen[slot] = index
    return np.sort(chosen)


def sample(train):
    """Return a fit-only view. Keep the original split for all cache writes."""
    if not isinstance(train, TrainingSplit) or train.get("projected"):
        raise ValueError("expected unprojected B training split")
    x, y = train["x"], train["y"]
    n = len(y)
    if not n or x.shape != (n, 136) or y.shape != (n,):
        raise ValueError("invalid IMS training rows")
    cut = 4*n//5
    count = n//3
    prefix = 4*count//5
    # Need room for both endpoints and two potentially distinct extrema.
    if min(prefix, count-prefix) < 4:
        idx = np.arange(n)
    else:
        idx = np.r_[_prototypes(x[:cut], y[:cut], prefix),
                    cut + _prototypes(x[cut:], y[cut:], count-prefix)]
    result = TrainingSplit(train)
    for k in ("x", "y", "new", "cohort"):
        if k in train:
            result[k] = train[k][idx]
    for k in ("ids", "keys"):
        if k in train:
            result[k] = [train[k][i] for i in idx]
    # sha256 identifies the originating file, including rows not selected.
    result.pop("file", None)
    result["sampling"] = dict(method="health_medoid" if len(idx) < n else "small_split",
                              total=n, selected=len(idx), prefix=4*len(idx)//5)
    return result
