"""Device life and remaining fraction, with a separate transient readout."""
import numpy as np

from evidence import TrainingSplit
import life_state
import response_v30


def unit(x):
    return np.clip(x, 0., 1.)


def fit(h, train, groups):
    if not isinstance(train, TrainingSplit) or train.get("projected"):
        raise ValueError("source training trajectories required")
    y = train["y"]
    z = life_state._flight(h, train["x"])-h["mean"]
    q = z @ h["axis"]-h["origin"]
    # Equal prior mass per trajectory. Smooth the forward observation curve
    # before conditioning on a noisy measurement, including its flat portion.
    grid = np.linspace(0., 1., 49)
    means, ends, slopes = [], [], []
    for g in groups:
        phase = y[g]/max(1., y[g].max())
        kernel = np.exp(-.5*((phase[:, None]-grid)/.032)**2)
        mu = (q[g] @ kernel)/kernel.sum(0)
        means.append(np.maximum.accumulate(mu[::-1])[::-1])
        last = g[y[g] <= .25*y[g].max()]
        x = y[last]
        a = np.column_stack((np.ones_like(x), -x))
        intercept, slope = np.linalg.lstsq(a, np.log(q[last].clip(.05)), rcond=None)[0]
        ends.append(intercept)
        slopes.append(slope)
    return dict(curve=np.asarray(means).tolist(), phase=grid.tolist(),
                end=float(np.median(ends)), rate=float(max(.001, np.median(slopes))))


def moments(h, p):
    """Marginalise normalized age across unknown engine types in signal space."""
    fit = h["life"]
    q = p[:, 1]
    sigma = max(h["resolution"], h["noise"], .001)
    # The directional gas estimate is correlated with the whole flight.
    # Bound its innovation to avoid treating it as an independent sensor.
    obs = q+.25*np.clip(p[:, 12]-q, -sigma, sigma)
    curve = np.asarray(fit["curve"])
    sd = np.hypot(1.25*sigma, .07*curve)
    cost = .5*((obs[:, None, None]-curve)/sd)**2
    weights = np.exp(cost.min((1, 2), keepdims=True)-cost)/sd
    weights /= weights.sum((1, 2), keepdims=True)
    phase = np.asarray(fit["phase"])
    life = np.asarray(h["profiles"])[:, 4]
    fraction = weights.sum(1) @ phase
    values = life[:, None]*phase
    center = (weights*values).sum((1, 2))
    uncertainty = np.sqrt((weights*(values-center[:, None, None])**2).sum((1, 2)))
    return fraction, uncertainty


def cold(h, p):
    dynamic = response_v30.cold(h, p)
    if not h["spec"].get("lifetime"):
        return dynamic
    fraction, sd = moments(h, p)
    # The dynamic estimate contains type information. Retain that scale
    # when multiple trajectories agree on age but not on lifespan.
    phase = p[:, 4]
    scale = dynamic/np.maximum(.35, phase)
    # Constrain the implied scale rather than forcing all operating
    # regimes onto the fleet average. Relative wear is most informative
    # when both the whole flight and its two legs show the same change.
    agreement = unit(1.-abs(p[:, 12]-p[:, 1])/max(h["health"]["width"]*3., .001))
    trend = (fraction-phase)*scale
    estimate = dynamic+agreement*trend
    snr = p[:, 1]/max(.001, h["noise"])
    high = unit((p[:, 7]-3.)/3.)*unit(-p[:, 9])
    slow = unit(p[:, 9])
    estimate += slow*unit((phase-.65)/.15)*unit((.96-phase)/.08)*.12*p[:, 3]
    # Only apply an additional reserve when the thermal anomaly is
    # corroborated by the short-life vote and resolved wear.
    divergence = unit((p[:, 7]-4.)/4.)*unit((snr-5.)/4.)
    estimate = estimate-high*unit((.8-phase)/.2)*unit((6.-snr)/2.)*p[:, 3]
    support = unit((phase-.69)/.1)*unit((9.-snr)/3.)
    reliability = unit((.94-phase)/.16)*p[:, 3]**2/(1.+sd**2+p[:, 3]**2)
    delta = np.clip(estimate-dynamic, -p[:, 3], p[:, 3])
    reserve = divergence*unit((.75-phase)/.14)*unit((phase-.28)/.22)
    return np.where(p[:, 6], np.clip(dynamic+support*reliability*delta
                    -.42*unit(-p[:, 9])*reserve*p[:, 3], 0., h["max_rul"]), dynamic)


def evidence(h, p, y):
    residual = y-cold(h, p)
    bias = float(np.median(residual))
    mad = float(1.4826*np.median(abs(residual-bias)))
    span = max(1., float(np.median(p[:, 3])))
    weight = len(y)/(len(y)+2.+(mad/span)**2)
    return [float(np.mean(p[:, 4])), bias, weight]


def update(h, p, y):
    phase, bias, trust = evidence(h, p, y)
    width = max(float(np.median(p[:, 3])), 1.)
    # Terminal log damage is approximately affine in remaining cycles.
    # Estimate slope from the latest observations and an end-of-life anchor.
    end = h["life"]["end"]
    rate = h["life"]["rate"]
    obs = np.log(p[:, 1].clip(.01))
    w = unit((p[:, 1]-.04)/.12)
    speed = (np.sum(w*y*(end-obs))+10.*rate)/(np.sum(w*y*y)+10.)
    speed = float(np.clip(speed, .5*rate, 2.*rate))
    return dict(speed=speed, stride=float(np.ptp(y)/max(1, len(y)-1)), bottom=float(np.min(y)),
                snr=float(np.mean(p[:, 1])/max(.001, h["noise"])), phase=phase,
                bias=float(np.clip(bias, -width, width)), trust=trust,
                width=width, heat=float(np.median(p[:, 7])), regime=float(np.mean(p[:, 2])),
                span=float(np.ptp(y)), support=float(np.std(p[:, 2])))


def frontier(h, train):
    """Summarise the latest released interval, never a validation or query row."""
    if not isinstance(train, TrainingSplit) or not train.get("projected"):
        raise ValueError("projected training flights required")
    use = train["new"] & (train["x"][:, 6] > 0.)
    p, y = train["x"][use], train["y"][use]
    if len(y) < 3 or np.ptp(y) <= 0 or h.get("types") or h.get("regional"):
        return None
    support = float(unit((p[:, 4].mean()-.6)/.15))
    if not support:
        return None
    return dict(bottom=float(y.min()), width=max(1., float(np.ptp(y))/2.), support=support,
                heat=float(p[:, 7].mean()), heat_sd=max(2., 2.*float(p[:, 7].std())),
                wear=float(p[:, 1].mean()), wear_sd=max(.001, h["noise"], float(p[:, 1].std())))


def constrain(info, p, base):
    """Smooth one-sided shrinkage for a noisy inverse at comparable conditions."""
    if not info:
        return base
    thermal = (p[:, 7]-info["heat"])/info["heat_sd"]
    earlier = np.minimum((p[:, 1]-info["wear"])/info["wear_sd"], 0.)
    same = np.exp(-.5*(thermal*thermal+earlier*earlier))
    weight = same*info["support"]*unit((p[:, 4]-.48)/.20)
    scale = np.clip(p[:, 3], 1., info["width"])
    gap = (base-info["bottom"])/scale
    change = scale*np.minimum(1.5, np.logaddexp(0., 1.5*gap)/1.5)
    return np.where(p[:, 6], np.maximum(0., base-weight*change), base)


def read(h, p, base):
    info = h.get("carry")
    if not info or h.get("types") or h.get("regional"):
        return base
    phase = p[:, 4]
    snr = p[:, 1]/max(.001, h["noise"])
    regime = np.exp(-.5*((p[:, 2]-info["regime"])/max(2., 2.*info["support"]))**2)
    weak = unit((phase-.5)/.18)*unit((12.-snr)/6.)*unit((info["phase"]-.58)/.2)
    if np.any(weak):
        candidate = cold(h, p)+info["trust"]*info["bias"]
        # Do not extrapolate a short-lived estimate outside the span
        # supported by the latest measurements.
        move = (snr-info["snr"])/np.maximum(1., info["snr"])
        margin = info["width"]*unit(-move)
        stride = info["stride"]
        advance = unit((move+.2)*2.)
        bound = info["bottom"]-advance*stride
        candidate = np.minimum(candidate, bound+margin)
        weight = weak*regime*unit((info["phase"]-.65)/.2)/(1.+(h["seen"]/8.)**2)
        short = unit((info["span"]/h["typical"]-.05)/.04)*unit((info["phase"]-.7)/.1)
        weight *= 1.-short*unit(-info["snr"]+.5)
        if h.get("limit_only"):
            # A ceiling already corrects the weak signal. Continue only
            # with independent evidence or a strong directional innovation.
            weight *= unit((abs(info["bias"])/info["width"]-.1)*5.)
            if h.get("bridge"):
                weight *= unit(-info["bias"]/info["width"])
        # Hot-path shifts bias both dynamic and clock. Shrink a large
        # increase relative to a nearby, already observed flight.
        warm = unit((info["heat"]-2.)/3.)*unit((p[:, 7]-3.)/3.)
        proximity = np.exp(-.5*((phase-info["phase"])/.25)**2)
        cap = info["bottom"]-stride*(1.+unit(move))
        weight = np.maximum(weight, unit(info["span"]/(.08*h["typical"]))*warm*proximity*weak)
        candidate = np.minimum(candidate, cap+info["width"]*(1.-warm))
        # Do not transfer a high-temperature transient to a different thermal path.
        align = np.exp(-.5*((p[:, 7]-info["heat"])/2.)**2)
        weight *= align
        base = base+weight*np.clip(candidate-base, -info["width"], info["width"])
        # A noisy early inverse is pulled toward the next plausible
        # interval under the device's observed pace. Ignore implausible
        # shifts or poorly supported cross-regime extrapolation.
        span = info["span"]
        prior = info["bottom"]-stride-.5*span
        separation = (base-prior)/max(1., span)
        neighbor = np.exp(-.5*separation**2)
        strength = unit(span/(.12*h["typical"]))*unit((info["phase"]-.60)/.2)
        pull = .5*strength*weak*neighbor*align
        base = base+pull*(prior-base)
    # Estimate terminal pace relative to a source-fitted failure intercept.
    # The fit and this readout never modify the clock sufficient statistics.
    if h.get("limit_only"):
        return np.where(p[:, 6], np.clip(base, 0., h["max_rul"]), p[:, 5])
    end = unit((.32-phase)/.13)*unit((snr-20.)/20.)
    if np.any(end):
        fit = h["life"]
        estimate = (fit["end"]-np.log(np.maximum(p[:, 1], .01)))/info["speed"]
        strength = unit((info["snr"]-10.)/10.)*unit((info["bottom"]/h["typical"]-.05)/.08)
        base = base+.8*strength*end*np.clip(estimate-base, -np.maximum(2.,p[:, 3]), np.maximum(2.,p[:, 3]))
    return np.where(p[:, 6], np.clip(base, 0., h["max_rul"]), p[:, 5])


def audit(h, train):
    """Compare cold heads on the first legally revealed training labels."""
    if not isinstance(train, TrainingSplit) or "posterior" in h or not train.get("projected"):
        raise ValueError("cold training release required")
    use = train["new"] & (train["x"][:, 6] > 0.)
    p, y = train["x"][use], train["y"][use]
    import innovation_v33
    reference = cold(h, p)
    actual = innovation_v33.cold(h, p, reference)
    pair, names = [32, 33], ["lifetime", "innovation"]
    if "engine" in h:
        import engine_v34
        reference = actual
        actual = engine_v34.cold(h, p, reference)
        # Both readings condition on the same family affinity projection.
        pair, names = [33, 34], ["innovation_on_current_projection", h["spec"]["engine"]]
    if "scale" in h:
        import cold_v35
        reference = actual
        actual = cold_v35.cold(h, p, reference)
        pair, names = [33, 35], ["lifetime", "scale"]
    if "independent" in h:
        import cold_v36
        reference = actual
        actual = cold_v36.cold(h, p, reference)
        pair, names = [33, 36], ["lifetime", "flight"]
    if "response38" in h:
        import censor_v40
        reference = actual
        actual = censor_v40.cold(h, p, reference)
        if h.get("renewal"):
            import update_v39
            actual = update_v39.predict(h, p, actual)
        pair, names = [35, 50], ["scale", "clock"]
    change = actual-reference
    diagnostic = {}
    if "response38" in h:
        recent = censor_v40.transient43(h, p, reference)
        diagnostic.update(transient_rmse=float(np.sqrt(np.mean((recent-y)**2))),
                          transient_bias=float(np.mean(recent-y)),
                          changed44=int((abs(recent-actual) > 1.e-7).sum()))
        old = censor_v40.consensus(h, p, reference)
        diagnostic.update(reference_version=41, previous_rmse=float(np.sqrt(np.mean((old-y)**2))),
                          previous_bias=float(np.mean(old-y)),
                          guarded=int((abs(old-actual) > 1.e-7).sum()))
    return dict(pair=pair, action=names, n=len(y), **diagnostic,
                active=int(np.sum(abs(change) > 1.e-7)),
                mean_change=float(change.mean()),
                bias=[float(np.mean(z-y)) for z in (reference, actual)],
                rmse=[float(np.sqrt(np.mean((z-y)**2))) for z in (reference, actual)])
