"""C thermal moments and a training-only Student t gas-path readout."""
from base64 import b64decode, b64encode
from functools import lru_cache

import numpy as np

I, J = np.triu_indices(9)
GAS_CHANNELS = (3, 4, 5, 6, 7, 9, 11, 13, 14, 15, 16, 17)


def features(x, stats):
    """Share the flight and operating-condition products with the thermal head."""
    x = np.asarray(x, float)
    if x.shape != (512, 18) or not np.isfinite(x).all():
        raise ValueError('invalid C flight')
    a, b, c, d = ((x[:, :4] - [20000, .6, 70, 460]) / [14000, .2, 15, 50]).T
    aa, bb, cc, dd = a*a, b*b, c*c, d*d
    ab, bc, bd, cd = a*b, b*c, b*d, c*d
    # Sum in time order once, retaining the thermal head's float64 reductions.
    terms = np.empty((len(x), 63))
    w, f, u = terms[:, :26], terms[:, 28:54], terms[:, 54:]
    w.T[:] = [a, b, c, d, aa, bb, cc, dd, ab, a*c, a*d, bc, bd, cd,
              a**3, b**3, c**3, d**3, aa*c, bb*c, cc*a, cc*b, ab*c,
              ab*b, aa*b, np.ones(len(a))]
    temp = x[:, 6:8]
    terms[:, 26:28] = temp
    if x[:, GAS_CHANNELS].min() <= 0:
        # Zero marks an unavailable gas path. Keep this flight's thermal statistics.
        terms[:, 28:] = 0.
    else:
        t, p = x[:, 3], x[:, 9]
        r = np.sqrt(t / 518.67)
        s, h = (x[:, 15]/r - 2100.) / 350., np.log(p/8.)
        ss = s*s

        f.T[:] = [s, b, c, d, h, ss, s*b, s*c, s*d, s*h, bb, bc, bd, b*h, cc,
                  cd, c*h, dd, d*h, h*h, ss*s, ss*b, ss*c, ss*d, ss*h, ss*ss]

        u.T[:] = [x[:, 4]/t, x[:, 5]/x[:, 4], x[:, 6]/t, x[:, 7]/x[:, 6],
                  x[:, 11]/p, x[:, 13]/x[:, 11], x[:, 14]/p, x[:, 16]/r, x[:, 17]*r/p]
        np.log(u, out=u)
    means = terms.mean(0)
    # Within-flight response to throttle changes and deceleration. Preserve
    # the original 63 columns and append two centered cross moments.
    change = np.diff(c, prepend=c[0])
    shifts = np.stack([np.abs(change), np.maximum(-change, 0.)])
    shifts -= shifts.mean(1, keepdims=True)
    shifts /= shifts.std(1, keepdims=True) + .001
    response = shifts @ terms[:, 28:] / len(x)
    if stats is not None:
        f -= means[28:54]
        u -= means[54:]
        for k, v in (('gram', w.T @ w), ('rhs', w.T @ temp),
                     ('gas_gram', f.T @ f), ('gas_rhs', f.T @ u)):
            if k in stats:
                stats[k] += v
            else:
                stats[k] = v
    return np.concatenate((means, response.ravel()))


def thermal_arrays(model, head):
    """Materialize the frozen A7 coefficients once per model and anchor."""
    cached = getattr(model, '_thermal_arrays', None)
    if cached is None or cached['anchor'] != head['anchor']:
        def array(value):
            result = np.asarray(value, float)
            result.flags.writeable = False
            return result
        cached = head.copy()
        for k in ('beta', 'mean', 'scale', 'lower', 'upper', 'centers', 'weights'):
            cached[k] = array(head[k])
        cached['initial'] = {k: array(v) for k, v in head['initial'].items()}
        model._thermal_arrays = cached
    return cached


def fit(gas, stats, y):
    """Fit once from the training split and its within-flight normal equations."""
    y = np.asarray(y, float)
    if (y.ndim != 1 or not y.size or gas.shape != (y.size, 35) or (y < 0).any()
            or not np.isfinite(y).all() or not np.isfinite(gas).all()):
        raise ValueError('invalid gas training data')
    beta = np.linalg.solve(stats['gas_gram'] + .001*np.eye(26), stats['gas_rhs'])
    z = gas[:, 26:] - gas[:, :26] @ beta
    grid, inv, count = np.unique(y, return_inverse=True, return_counts=True)
    delta = y - grid[:, None]
    width = np.clip(2. + .09*grid, 2., 8.)
    w = np.exp(-.5*(delta/width[:, None])**2)
    w /= w.sum(1, keepdims=True)
    center = (w*delta).sum(1, keepdims=True)
    spread = (w*(delta-center)**2).sum(1, keepdims=True)
    mu = (w*(1. - center*(delta-center)/np.maximum(spread, 1.e-10))) @ z
    error = z - mu[inv]
    scale = np.maximum(np.sqrt(np.mean(error**2, axis=0)), 1.e-8)
    res = error/scale
    # Only 45 distinct second moments per life. Shrink toward the pooled
    # second moment, then the diagonal. The intercept vanished on centering.
    second = res[:, I]*res[:, J]
    moment = .8*(w @ second) + .2*second.mean(0)
    cov = np.empty((len(grid), 9, 9))
    cov[:, I, J] = cov[:, J, I] = moment
    eye = np.eye(9)
    cov = .90*cov + .10*eye*cov + .001*eye
    mass = np.log(count/count.sum()) - .5*np.linalg.slogdet(cov)[1]
    precision = np.linalg.inv(cov)
    rows = np.column_stack((grid, mass, mu, precision[:, I, J]))
    packed = np.concatenate((beta.ravel(), scale, rows.ravel())).astype('<f8', copy=False)
    if not np.isfinite(packed).all():
        raise ValueError('nonfinite inverse')
    return dict(taper=np.quantile(y, [.35, .6]).tolist(),
                limit=float(grid[count == count.max()].max()), data=b64encode(packed).decode('ascii'))


@lru_cache(maxsize=2)
def _decode(data):
    # Cache only the fitted parameters. No queries, labels or file handles.
    values = np.frombuffer(b64decode(data, validate=True), dtype='<f8')
    beta = values[:26*9].reshape(26, 9)
    scale = values[26*9:27*9]
    rows = values[27*9:].reshape(-1, 56)
    if not len(rows) or not np.isfinite(values).all() or (scale <= 0).any():
        raise ValueError('invalid inverse')
    precision = np.empty((len(rows), 9, 9))
    precision[:, I, J] = precision[:, J, I] = rows[:, 11:]
    precision.flags.writeable = False
    return beta, scale, rows[:, 0], rows[:, 1], rows[:, 2:11], precision


def predict(head, gas, a7):
    """Blend only above training Q35. No batch-level inference statistics."""
    a7 = np.asarray(a7, float)
    if (a7.ndim != 1 or gas.shape != (a7.size, 35) or not np.isfinite(gas).all()
            or not np.isfinite(a7).all() or (a7 < 0).any()):
        raise ValueError('invalid gas query')
    lo, hi = head['taper']
    active = (a7 > lo) & gas.any(axis=1)
    out = a7.copy()
    if not active.any():
        return out
    beta, scale, grid, mass, mu, precision = _decode(head['data'])
    x = gas[active]
    z = x[:, 26:] - x[:, :26] @ beta
    v = (z[:, None, :] - mu) / scale
    d2 = np.einsum('nki,kij,nkj->nk', v, precision, v)
    logp = mass - 7.*np.log1p(np.maximum(0., d2)/5.)
    p = np.exp(logp - logp.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    mean = p @ grid
    slack = np.sum(p*np.abs(grid - mean[:, None]), axis=1)
    a = a7[active]
    weight = .5*np.minimum((a-lo)/max(hi-lo, 1.e-8), 1.)
    out[active] = a + weight*(np.minimum(mean, head['limit']+slack) - a)
    return out
