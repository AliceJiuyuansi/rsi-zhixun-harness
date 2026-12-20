"""A training-only correction for the first estimate on an unseen engine."""
import numpy as np

from evidence import TrainingSplit
import life_state
import sysid_v30


def _unit(x):
    return np.clip(x, 0., 1.)


def _within(groups, x, residual):
    # Match phase errors within each trajectory, independent of its lifespan.
    centers = np.array([x[g].mean(0) for g in groups])
    u = np.vstack([x[g]-c for g, c in zip(groups, centers, strict=True)])
    y = np.concatenate([residual[g]-residual[g].mean() for g in groups])
    scale = u.std(0).clip(1.e-10)
    a = (u-u.mean(0))/scale
    weight = np.linalg.solve(a.T@a+1.e-5*len(a)*np.eye(a.shape[1]), a.T@y)/scale
    return dict(center=centers.mean(0).tolist(), coef=weight.tolist())


def _basis(h, q):
    return np.column_stack((q, np.sqrt(q.clip(0)), np.arcsinh(q/max(h["noise"], .001)), q*q))


def _ridge(x, y, ridge):
    mu = x.mean(0)
    sd = x.std(0).clip(1.e-10)
    a = (x-mu)/sd
    coef = np.linalg.solve(a.T@a+len(x)*ridge*np.eye(a.shape[1]), a.T@(y-y.mean(0)))/sd[:, None]
    return coef, y.mean(0)-mu@coef


def fit(h, train, groups):
    if not isinstance(train, TrainingSplit) or train.get("projected"):
        raise ValueError("initial training flights required")
    x, y, stats = train["x"], train["y"], train["condition"]
    z = life_state._flight(h, x)-h["mean"]
    q = z @ h["axis"]-h["origin"]
    _, _, phase = life_state._population_rul(h, q, np.zeros_like(q), np.zeros_like(q))
    truth = np.zeros_like(y)
    for g in groups:
        truth[g] = y[g]/max(y[g].max(), 1.)
    u = x[:, 219:255]
    slow = _within(groups, u, (phase-truth)*h["typical"])
    local = sysid_v30.predict(h["sysid"], u)[:, 0]
    hot = _within(groups, u[:, :12], local-truth*h["typical"])

    # Remove operating conditions from log(P15/P2), then remove the
    # common core wear trend from both pressure and remaining life.
    d = x[:, 18:73]
    xx = stats["xx"]
    var = xx.diagonal()/(512*len(x))+d.var(0)
    axis = np.linalg.solve(xx+1.e-6*512*len(x)*np.diag(var.clip(1.e-12)), stats["bypass_rhs"])
    base = _basis(h, q)
    labels = np.column_stack((x[:, 255]-d@axis, y))
    reg, off = _ridge(base, labels, .001)
    r = labels-base@reg-off
    slope, _ = _ridge(r[:, :1], r[:, 1:], .4)
    return dict(slow=slow, hot=hot, axis=axis.tolist(), coef=reg[:, 0].tolist(),
                offset=float(off[0]), slope=float(slope[0, 0]))


def _gates(p):
    phase, heat, vote = p[:, 4], p[:, 7], p[:, 9]
    slow = _unit((vote-.5)/.35)*_unit((2.-heat)/2.)
    hot = _unit((phase-.5)/.2)*_unit((heat-5.)/2.)
    return slow, hot


def active(p, original):
    slow, hot = _gates(p)
    if slow[0] > 0. and p[0, 4] > .60:
        return True, True, True
    return bool(original[0] or hot[0] > 0.), original[1], original[2]


def correction(h, p, x):
    state = h["innovation"]

    def estimate(key, features):
        spec = state[key]
        return np.clip((features-spec["center"]) @ spec["coef"], -5., 5.)

    slow, hot = _gates(p)
    u = x[:, 219:255]
    offset = slow*_unit((p[:, 4]-.60)/.20)*estimate("slow", u)+hot*estimate("hot", u[:, :12])
    z = x[:, 255]-x[:, 18:73]@state["axis"]
    residual = z-_basis(h, p[:, 1])@state["coef"]-state["offset"]
    spread = p[:, 3].clip(1.)
    pressure = _unit((p[:, 4]-.45)/.3)*np.clip(residual*state["slope"], -spread, spread)
    return np.where(p[:, 6], (1.-slow)*pressure-offset, 0.)


def cold(h, p, base):
    if "innovation" not in h or "posterior" in h:
        return base
    return np.where(p[:, 6], np.clip(base+p[:, 17], 0., h["max_rul"]), base)
