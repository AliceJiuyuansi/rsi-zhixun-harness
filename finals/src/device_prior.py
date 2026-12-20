"""Cold RUL by gas-path operating regime and the shape of cross-engine forecasts."""
import numpy as np


def fit(h, z, groups):
    # Training units get equal votes. Keep wear out of this distance by
    # calibrating orthogonal directions in the healthy third of each life.
    modes = z @ h["auxiliary"]
    healthy = [modes[g[:max(1, len(g)//3)]] for g in groups]
    center = np.median([np.median(v, axis=0) for v in healthy], axis=0)
    scale = np.median([v.std(0) for v in healthy], axis=0)
    return dict(regime_center=center.tolist(), regime_scale=scale.clip(.05).tolist())


def infer(h, modes, forecasts, phase, cold):
    """forecasts: one noise-marginalized RUL estimate per training engine."""
    z = np.abs((modes-h["regime_center"])/h["regime_scale"])
    novelty = np.clip((z.max(1)-4.)/4., 0., 1.)
    # Slow and fast hypotheses differ most where a healthy trace saturates.
    # Infer signed agreement AFTER integrating out measurement uncertainty.
    if forecasts.shape[1] < 3:
        # With two sources mean and median coincide for every observation.
        # Do not interpret a missing asymmetry statistic as an average life.
        return cold, novelty, np.zeros_like(cold)
    spread = max(h["scatter"], 1.)
    skew = (forecasts.mean(1)-np.median(forecasts, axis=1))/spread
    vote = np.tanh(8.*skew)
    if "affinity" in h:
        import affinity_v34
        vote = affinity_v34.adjust(h["affinity"], modes, vote, phase)
    healthy = np.clip((phase-.70)/.25, 0., 1.)
    # Limit positive extrapolation even if the fleet contains a very long outlier.
    slow = np.minimum(1.+1.5*healthy**2, .20*h["typical"]/spread)
    fast = 1.5-healthy**2
    delta = vote*np.where(vote >= 0., slow, fast)
    # An unfamiliar gas-path regime gets a conservative population prior.
    # A single unusual channel is weaker evidence than several unusual modes.
    broad = np.clip((np.median(z, axis=1)-3.)/3., 0., 1.)
    horizon = h["typical"] + spread*((1.-novelty)*delta-(.5+broad)*novelty)
    fade = np.clip((phase-.40)/.25, 0., 1.)
    estimate = cold+fade*(phase*horizon-cold)
    return estimate.clip(0., h["max_rul"]), novelty, vote


def predict(h, q, modes, cold, phase):
    grid = np.linspace(-4., 4., 17)
    mass = np.exp(-.125*grid**2)
    mass /= mass.sum()
    query = q[:, None]+h["resolution"]*grid
    forecasts = np.column_stack([np.interp(query, *line) @ mass for line in h["curves"]])
    return infer(h, modes, forecasts, phase, cold)
