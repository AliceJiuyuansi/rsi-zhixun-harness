"""Conservative C readout before the first accepted local update."""
import numpy as np
from c_inverse import _decode
from evidence import TrainingSplit


def _gas(head, gas):
    beta = _decode(head["inverse_c"]["data"])[0]
    support = head["support"]
    return (gas[:, 26:] - gas[:, :26] @ beta - support["mean"])/support["scale"]


def _pairs(z):
    # Conditional temperature vs pressure and corrected rotor speed vs fuel.
    return z[:, (1, 7)] - z[:, (6, 8)]


def fit_guard(head, train):
    """Remove common wear from four auxiliary sensors using training rows only."""
    if not isinstance(train, TrainingSplit) or train.get("projected"):
        raise ValueError("initial training split required")
    mask = train["y"] > 30.
    if mask.sum() < 12:
        return None
    z = _gas(head, train["x"][mask, 46:81])
    basis = np.column_stack((np.ones(len(z)), z[:, 2]))
    coef = np.linalg.lstsq(basis, z, rcond=None)[0]
    error = z - basis @ coef
    scale = error.std(0).clip(1e-7)
    spread = _pairs(error/scale).std(0).clip(.01)
    return dict(coef=coef.tolist(), scale=scale.tolist(), spread=spread.tolist())


def protect(head, gas, thermal, reference, signature, consensus, window):
    """Bound upward extrapolation when the two uncalibrated models disagree."""
    active = (reference > 25.) & gas.any(axis=1)
    if not active.any():
        return window.copy()
    guard = head["guard"]
    z = _gas(head, gas[active])
    basis = np.column_stack((np.ones(len(z)), z[:, 2]))
    errors = (z - basis @ guard["coef"])/guard["scale"]
    delta = (_pairs(errors)/guard["spread"]).clip(-1., 1.)
    health = -.8*z[:, 2] - .2*thermal[active, 0]
    p, c = reference[active], consensus[active]
    def ramp(x):
        return np.clip(x, 0., 1.)
    divergence = ramp((signature[active]-.003)/.015)
    agreement = ramp((c-p+1.)/4.)
    conflict = ramp((p-c-1.)/5.)
    correction = (2. - 2.*delta[:, 0] - delta[:, 1] + 40.*(health-.70).clip(-.12, .12)
                  + 6.*ramp((p-56.)/9.) - 12.*ramp((p-57.)/6.) + 2.*agreement)
    upper = c + 5. + 6.*agreement - 3.*conflict
    safe = window[active] + ramp((p-38.)/14.)*(1.-divergence)*correction
    result = window.copy()
    result[active] = np.minimum(safe, upper) - 3.*divergence*ramp((50.-p)/10.)*ramp((p-25.)/10.)
    return result.clip(0., head["max_rul"])
