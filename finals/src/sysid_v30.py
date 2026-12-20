"""Single-flight finite impulse response identification for cold-start C."""
from itertools import combinations_with_replacement

import numpy as np


WIDTH = 36


def _terms(s):
    # Same input and gas coordinates as flight.observe. The fast path shares
    # those matrices. Independent callers may supply the raw flight alone.
    _, mach, angle, t, a, b, c, d, _, p, _, u, v, w, z, fan, core, fuel = s.T
    theta = np.sqrt(t/518.67)
    terms = [(fan/theta-2050.)/300., (mach-.58)/.12, (t-480.)/24.,
             np.log(p/8.), (angle-65.)/15.]
    for degree in (2, 3):
        for cols in combinations_with_replacement(range(5), degree):
            term = terms[cols[0]]
            for j in cols[1:]:
                term = term*terms[j]
            terms.append(term)
    low = np.log(a/t)/np.log(u/p)
    high = np.log(b/a)/np.log(w/u)
    gas = np.log(np.column_stack((core/theta/8000., a/t, b/a, c/b, d/c, u/p,
                                  w/u, z/p, fuel*theta/p, low, high, v/w)))
    return np.column_stack(terms), gas


def observe(s, counts=None, design=None, response=None, *, active=(True, True, True)):
    """Return three sets of 12 estimated equilibrium gas responses.

    Calculate the change per 20 original samples using the distance between
    adjacent bin centers. This does not assume a fixed physical sample rate.
    Lagged inputs are zero at the left boundary, without end-to-start wrap.
    Prediction may omit a curve only after determining its exact zero gain.
    """
    if design is None or response is None:
        design, response = _terms(np.asarray(s, dtype=float))
    n = len(design)
    if counts is None:
        counts = 20*n
    if type(counts) is not int or counts < n:
        raise ValueError("invalid sample_count")
    weak, long, hot = active
    if not (weak or long or hot):
        return np.zeros(WIDTH)
    width, extra = divmod(counts, n)
    sizes = width + (np.arange(n) < extra)
    step = (sizes[:-1]+sizes[1:])/40.
    drives = np.column_stack((design[:, :5], response[:, 8]))
    rate = np.zeros_like(drives)
    rate[1:] = np.diff(drives, axis=0)/step[:, None]
    lag = np.zeros_like(drives)
    lag[1:] = rate[:-1]
    # The same centered normal equations serve all three transfer models.
    fir = np.column_stack((rate, lag))
    degree = 55 if long else 20 if hot else 5
    blocks = (fir, design[:, :degree])
    if hot:
        blocks += (np.abs(fir),)
    phi = np.column_stack(blocks)
    center = phi.mean(0)
    phi -= center
    gram, rhs = phi.T @ phi, phi.T @ response
    background = response.mean(0)

    def steady(cols, ridge):
        a = gram[np.ix_(cols, cols)]
        a.flat[::len(cols)+1] += ridge*n
        # We need only the intercept, not all 12 regression vectors.
        dual = np.linalg.solve(a.T, center[cols])
        return background-dual @ rhs[cols]

    out = np.zeros(WIDTH)
    if weak:
        out[:12] = steady(np.arange(17), .005)
    if long:
        out[12:24] = steady(np.arange(67), .01)
    if hot:
        out[24:] = steady(np.r_[0:32, (12+degree):(24+degree)], .005)
    return out


def active(h, row):
    """Matches the supports of the three multipliers in fuse."""
    q = row[1]/max(.001, h["noise"])
    resolved = row[4] > .5 and q > 1.
    return q < 2., resolved and row[9] > 0., resolved and row[9] < 0. and row[7] > 4.


def fit(x, y, groups):
    """Calibrate the three wear proxies using source training engines only."""
    ids = np.concatenate(groups)
    span = np.array([y[g].max() for g in groups])
    typical = float(np.average(span, weights=[len(g) for g in groups]))
    phase = np.concatenate([y[g]/max(1., life) for g, life in zip(groups, span)])
    target = np.column_stack((phase, y[ids]/typical, y[ids]/typical))
    rates = np.array([4., 6., 4.])
    values = np.exp(-target*rates)
    mean, sd = x[ids].mean(0), x[ids].std(0).clip(1.e-12)
    a = ((x[ids]-mean)/sd).reshape(len(ids), 3, 12)
    center = values.mean(0)
    weights = []
    for j, ridge in enumerate((1.e-5, .001, 1.e-5)):
        b = a[:, j]
        gram = b.T @ b+ridge*len(b)*np.eye(12)
        weights.append(np.linalg.solve(gram, b.T @ (values[:, j]-center[j])))
    return dict(mean=mean.tolist(), sd=sd.tolist(), center=center.tolist(),
                weights=np.asarray(weights).tolist(), rates=rates.tolist(), scale=typical)


def predict(params, x):
    """Raw estimates. Column 0 uses a population clock. 1 and 2 predict cycles."""
    z = ((x-params["mean"])/params["sd"]).reshape(len(x), 3, 12)
    score = np.einsum("ijk,jk->ij", z, params["weights"])+params["center"]
    rates = np.asarray(params["rates"])
    phase = -np.log(np.clip(score, np.exp(-rates), 1.))/rates
    return phase*params["scale"]


def _unit(x):
    return np.clip(x, 0., 1.)


def fuse(h, p, base):
    """Apply corrections only to the deployed cold forecast, never its clock."""
    q = p[:, 1]/max(.001, h["noise"])
    band, phase, heat, vote = p[:, 3], p[:, 4], p[:, 7], p[:, 9]
    # Weak wear evidence: update only relative age. Use life estimates when
    # wear is resolved and corroborated by device type or thermal evidence.
    young = _unit(4.*(phase-.5))
    resolved = _unit(q-1.)
    weak = np.clip(p[:, 14]-phase*h["typical"], -band, band)
    long = np.clip(p[:, 15]-base, -band, band)
    hot = np.clip(p[:, 16]-base, -band, band)
    change = .25*(1.-resolved)*weak
    change += young*resolved*(.30*_unit(vote)*long+.25*_unit(-vote)*_unit((heat-4.)/3.)*hot)
    return np.where(p[:, 6], np.clip(base+change, 0., h["max_rul"]), base)
