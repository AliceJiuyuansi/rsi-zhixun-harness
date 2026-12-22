"""Predict the useful horizon of a new device from its first release."""
import numpy as np

from update_v39 import _interval, _unit


def fit_path(x, y, period, noise):
    """Profile a local trajectory and the within-release nuisance directions."""
    sig = x[:, 20:32]
    origin = sig.mean(0)
    r = sig-origin
    age = y.mean()-y
    tangent = period*(age @ r)/max(1.e-8, float(age@age))
    # Project off nuisance directions supported by the four anchor flights.
    kernel = r @ r.T + np.eye(len(r))
    plane = r.T @ np.linalg.solve(kernel, r)
    spread = np.maximum(1., np.mean(r*r, axis=0))
    return dict(gas=np.tanh(x[:, [25, 26, 27, 28, 31]]).mean(0).tolist(),
                anchor=origin.tolist(), tangent=tangent.tolist(),
                projection=plane.tolist(), spread=spread.tolist(),
                wear=float(x[:, 1].mean()/noise-.2*x[:, 17].mean()),
                pulse=float(x[:, 16].mean()), noise=float(noise),
                heat=float(_unit((x[:, 7].mean()-1.)/2.)),
                center=float(max(0., y.min()-.5*(len(y)+2)*period)),
                mass=1.)


def compatibility(p, state, weight):
    """Score the measured path near the first few extrapolated cadences."""
    origin = state["anchor"]
    motion = p[:, 20:32]-origin
    tangent = np.asarray(state["tangent"])
    per_axis = np.asarray(state["spread"])
    gap = motion[:, None, :]-np.arange(0., 7., 2.)[None, :, None]*tangent
    path = ((gap*gap)/per_axis).mean(2).min(1)
    projection = motion @ state["projection"]
    cost = np.maximum(0., np.mean(motion*(motion-projection), axis=1))
    affinity = 1./(1.+((path+.25*cost)/2.)**4)
    pulse = p[:, 16]-state["pulse"]
    wear = p[:, 1]/state["noise"]-.2*p[:, 17]-state["wear"]
    recent = _unit(1.5-.1*wear)
    match = weight+.5*np.maximum(0., affinity-weight)
    return match*_unit(1.-pulse/8.)*recent


def fit_overlap(state, h, x, y, noise, draws, weak):
    """Allow a separate observation stream to overlap a late release."""
    bottom = float(y.min())
    vote = float(np.clip(x[:, 9].mean(), -1., 1.))
    span = max(y.max()+bottom/draws, h["typical"]*(1.+.2*vote))
    # The posterior needs a credible fleet lifetime. A weak device
    # vote can mimic a late start on a genuinely short-lived device.
    late = (1.-weak)*_unit((1.-bottom/span)*10.-2.)
    # Skip a reverse extrapolation on unsupported life scales.
    if late <= 0. or span > 256:
        return
    grid = np.arange(np.ceil(span))
    rate = h["kappa"]/span
    curve = (np.exp(-rate*grid)-np.exp(-rate*y).mean())/noise
    ahead = (grid < bottom)*_unit(1.5-(bottom-grid)/(.25*span))
    independent = np.exp(-.5*((grid-.70*span)/(.105*span))**2)
    state["overlap"] = dict(scale=float(span), cutoff=int(bottom),
                            prior=np.log((ahead+.15*independent).clip(1.e-24)).tolist(),
                            mu=curve.tolist(), late=float(late))


def overlap(state, change, pred):
    """Estimate how much probability lies on the older side of the release."""
    obs = state["overlap"]
    logits = obs["prior"]-.5*(change[:, None]-obs["mu"])**2
    mass = np.exp(logits-logits.max(1, keepdims=True))
    mass /= mass.sum(1, keepdims=True)
    backward = mass[:, obs["cutoff"]:].sum(1)
    expected = mass @ np.arange(mass.shape[1])
    return pred+obs["late"]*_unit(2.*backward)*np.clip(expected-pred, 0., .35*obs["scale"])


def combine(p, state, current, target, support):
    """Project residual disagreement onto a sensor-conditioned time prior."""
    motion = p[:, 20:32]-state["anchor"]
    # Large gas-path offsets can destroy absolute wear estimates. When the
    # operating signature has moved far outside the release, shrink that
    # estimate towards the mean arrival time of the next cohort.
    energy = np.mean(motion*motion, axis=1)
    reserve = energy**2/(energy**2+4.**4)
    clock = target+reserve*(state["center"]-target)
    phase = _unit((p[:, 4]-.25)/.25)
    evidence = .90*_unit(support)+.10*phase
    if state["heat"]:
        weight = compatibility(p, state, support)
        evidence = evidence+state["heat"]*(weight-evidence)
    gas = np.tanh(p[:, [25, 26, 27, 28, 31]])
    center = np.array(state["gas"])
    norm = np.maximum(1.e-8, np.linalg.norm(gas, axis=1)*np.linalg.norm(center))
    alignment = (gas@center)/norm
    change = p[:, 1]/state["noise"]-.2*p[:, 17]-state["wear"]
    aligned = _unit((alignment-.20)/.45)*_unit(.6+.5*change)
    aligned *= _unit(1.5-.05*change)*_unit(1.5+.35*change)
    evidence = np.maximum(evidence, aligned)
    # Retained parents can outlive the first predicted interval. For larger
    # advances than the release supports, do not extrapolate this adjustment.
    within = _unit(1.+(state["edge"]-change)/2.)
    plausible = _unit(1.+(current-state["low"])/state["stride"])
    # Integrate over the unknown lag, using the local clock as a second prior.
    resp = ((p[:, 1]/state["noise"]-.2*p[:, 17])[:, None]-state["curve"])
    likelihood = state["prob"]-.4*resp**2
    density = np.exp(likelihood-likelihood.max(1, keepdims=True))
    calendar = (density@np.arange(density.shape[1]-1., -1., -1.))/density.sum(1)
    clock += (1.-state["regular"])*.40*(1.-reserve)*np.clip(calendar-clock, -6., 6.)
    if "fleet" in state:
        # The first label need not have arrived near commissioning. Under
        # weak evidence for a shorter life, integrate the fleet rate against
        # the order statistics of remaining randomly sampled cycles.
        phase_age = p[:, 1]/state["noise"]-.25*p[:, 17]
        diff = (phase_age[:,None]-state["fleet"])/1.2
        score = state["mass_prior"]-.5*diff**2
        density = np.exp(score-score.max(1, keepdims=True))
        times = np.arange(density.shape[1]-1., -1., -1.)
        estimate = (density*times).sum(1)/density.sum(1)
        reliance = state["reliance"]*(1.-reserve)
        evidence += reliance*(1.-evidence)
        clock += reliance*(estimate-clock)
    # Trust a localized first reading over a cold absolute estimate.
    guard = _unit((p[:, 4]-.20)/.20)
    evidence *= within*(plausible*guard+aligned*(1.-plausible*guard))
    pred = current+evidence*(clock-current)
    if "overlap" in state:
        pred = overlap(state, change, pred)
    return np.where(p[:, 6], current+state["mass"]*(pred-current), current)


def select(h, train, val, result, audit):
    """A second readout of an accepted forecast. Never re-fit on validation."""
    import drift
    import renew_v36 as arrival
    import device_state
    if "new" not in val or "y" not in val or "x" not in val:
        return result
    r = h["renewal"]
    if "x" not in train or "y" not in train:
        return result
    valid = train["new"] & (train["x"][:, 6] > 0.)
    x, y = train["x"][valid], train["y"][valid]
    if (len(y) != 4 or x.shape[1] < 35 or y.min() <= 1.
            or not val["new"].any() or val["new"].all()):
        return result
    cadence = r["period"]
    noise = max(.001, h["noise"])
    state = fit_path(x, y, cadence, noise)
    rate = r["rate"]
    lower = max(0., y.min()-6.*cadence)
    expected = np.exp(-rate*y).mean()
    edge = (np.exp(-rate*lower)-expected)/noise
    state.update(edge=float(edge), low=float(lower), stride=cadence)
    span = int(y.min())
    life = float(y.max()+1.5*span/r["events"]["draws"])
    grid = np.arange(span-1., -1., -1.)
    speed = 1.08*h["kappa"]/life
    intercept = ((x[:, 1]-np.exp(-speed*y))/noise-.2*x[:, 17]).mean()
    interval = _interval(span, r["events"]["draws"], len(y)+1)
    broad = np.exp(-.5*((grid-.695*life)/(.067*life))**2)
    prior = .55*interval+.45*broad/broad.sum()
    state.update(curve=(np.exp(-speed*grid)/noise+intercept).tolist(), regular=r["regularity"],
                 prob=np.log(prior.clip(1.e-24)).tolist())
    short = _unit((h["typical"]-r["lifetime"])/cadence)
    cool = 1.-_unit((r["heat"]-1.)/2.)
    reliance = r.get("weak44", 0.)*short*cool*(1.-r["regularity"])
    if reliance > 0.:
        flight = h["kappa"]/h["typical"]
        predicted = np.exp(-flight*grid)/noise
        intercept = ((x[:, 1]-np.exp(-flight*y))/noise-.25*x[:, 17]).mean()
        state.update(fleet=(predicted+intercept).tolist(), reliance=float(reliance),
                     mass_prior=np.log(interval.clip(1.e-24)).tolist())
    fit_overlap(state, h, x, y, noise, r["events"]["draws"], r.get("weak44", 0.))
    current = device_state.predict(h, val["x"])
    r["transition49"] = state
    step = device_state.predict(h, val["x"])-current
    # One early validation observation carries uncertainty in its temporal
    # position, so measure excess error in units of the inferred spacing.
    bound = dict(historic_rmse=1.15*result["historic_rmse"],
                 rmse=1.15*result["rmse"],
                 fresh_rmse=result["fresh_rmse"]+2.*cadence,
                 worst_loss=1.35*result["worst_loss"])
    audit["transition_limits"] = bound
    for mass in (1., .75, .5, .25):
        trial = drift.score_projection(h, val, current+mass*step)
        if all(trial[k] <= lim+1.e-8 for k, lim in bound.items()):
            state["mass"] = mass
            audit.update(transition_mass=mass, transition_reference=arrival._metrics(result),
                         transition_metrics=arrival._metrics(trial))
            return trial
    r.pop("transition49")
    return result
