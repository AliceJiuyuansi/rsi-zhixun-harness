"""CPU signal readouts. Public validation is scored separately and never used by fit."""
from copy import deepcopy
from functools import lru_cache
import numpy as np
from baselines.data import read_dataset
from evidence import TrainingSplit, score

WIDTH = {"A": 96, "B": 128, "C": 239}
# The choices per task differ in genuine fitted-model hyperparameters.
PLANS = {
    "A": {"A0": {"ridge": 30.0}, "A2": {"ridge": 10.0}, "A7": {"ridge": 60.0}},
    "B": {"A0": {"penalty": .080, "cap": .75}, "A2": {"penalty": .075, "cap": .45}},
    "C": {"A0": {"method": "offset"}, "A7": {"family": "typed", "risk": "adaptive"},
          "A5": {"family": "typed", "risk": "pooled"},
          "A3": {"family": "typed", "risk": "pooled", "sensor": "pulse"},
          "A6": {"family": "typed", "risk": "pooled", "sensor": "pulse", "dynamic": True},
          "A4": {"family": "typed", "risk": "adaptive", "sensor": "range"}},
}
METHOD = {"A": "频带与平方包络岭分类", "B": "对数频带岭回归", "C": "气路磨损与设备寿命反演"}


def modulation(squared):
    """Resolve shaft-sideband peaks without letting a single impact dominate."""
    bounded = np.minimum(squared, 2.*squared.mean(-1, keepdims=True))
    envelope = np.abs(np.fft.rfft(squared, axis=-1)[..., 1:65])**2
    low = np.abs(np.fft.rfft(bounded, axis=-1)[..., 1:17])**2
    shape = squared.shape[:-1]+(16, 4)
    return np.concatenate((envelope.reshape(shape).sum(-1), low), axis=-1)



# Additional A columns go between the starter statistics and the old 96
# features. The latter remain byte-for-byte compatible with earlier heads.
BURST = 57


@lru_cache(maxsize=1)
def _cycle_basis():
    # Scan adjacent fractional orders instead of rounding to an FFT bin.
    f = np.r_[12.75:14.26:.25, 8.25:9.76:.25]
    z = np.exp((-2j*np.pi/1024.)*f[:, None]*np.arange(1024.))
    # Adjacent real and imaginary lanes preserve the temporal summation
    # order and avoid per-element conversion in mixed real/complex dot.
    return np.ascontiguousarray(z.T).view(np.float64)


def burst(squared):
    """A gain-free impact signature independent of carrier resonance."""
    n = len(squared)
    energy = squared / np.maximum(1.e-30, squared.mean(1, keepdims=True))
    limited = np.minimum(energy, 2.)
    amplitude = np.sqrt(energy)
    bins = np.array([3, 5, 6, 8, 9, 10, 11, 13, 14, 16, 18, 20, 25, 27, 28,
                     30, 39, 40, 41, 42, 54, 55, 56])-1

    def sidebands(u):
        p = np.abs(np.fft.rfft(u, axis=1)[:, 1:65])
        return p[:, bins]/np.maximum(1.e-12, p.mean(1, keepdims=True))

    def coherent(u):
        centered = u-u.mean(1, keepdims=True)
        coef = np.einsum("ij,jk->ik", centered, _cycle_basis()).view(np.complex128)
        power = np.abs(coef)**2/np.maximum(1.e-18, np.sum(centered**2, axis=1, keepdims=True))
        return power.reshape(n, 2, 7).max(2)

    # Sorted local energies distinguish intermittent from stationary
    # impacts. Check the inner race order across three demodulations.
    local = np.sort(energy.reshape(n, 32, 32).mean(-1), axis=1)
    raw, clip, rect = (coherent(z) for z in (energy, limited, amplitude))
    lock = .5*rect[:, 0]+.3*clip[:, 0]+.2*raw[:, 0]-.2*rect[:, 1]
    return np.column_stack((sidebands(energy), sidebands(limited), amplitude.mean(1),
                            (energy**2).mean(1), amplitude.max(1),
                            local[:, [0, 4, 8, 15, 23, 28, 31]], lock))


def _fit_burst(features, y, race):
    """Fit inner and outer impact modes with regularized pooled precision."""
    inner, _, outer = race
    if min((y == inner).sum(), (y == outer).sum()) < 8:
        return None
    idx = (y == inner) | (y == outer)
    z, labels = features[idx, :-1], y[idx]
    mu, sd = z.mean(0), np.maximum(z.std(0), 1.e-8)
    a = (z-mu)/sd
    centers, errors = [], []
    distinct = True
    for label in (inner, outer):
        v = a[labels == label]
        centered = v-v.mean(0)
        direction = centered[np.argmax((centered**2).sum(1))]
        for _ in range(6):
            part = centered@direction > 0.
            if min(part.sum(), len(v)-part.sum()) < 3:
                return None
            direction = v[part].mean(0)-v[~part].mean(0)
        # The two modes should span both weak and impulsive contacts.
        levels = z[labels == label, 47]
        distinct &= max(np.median(levels[part]), np.median(levels[~part])) > 2.*min(
            np.median(levels[part]), np.median(levels[~part]))
        for block in (v[part], v[~part]):
            centers.append(block.mean(0))
            errors.append(block-centers[-1])
    centers, errors = np.stack(centers), np.vstack(errors)
    gram = errors.T@errors/len(errors)+.5*np.eye(a.shape[1])
    proj = np.linalg.solve(gram, centers.T)
    offset = -.5*(centers.T*proj).sum(0)
    scores = (centers@proj+offset).reshape(4, 2, 2).max(-1)
    scale = max(1.e-8, float(np.abs(scores[:, 0]-scores[:, 1]).mean()))
    return dict(projection=(proj/sd[:, None]/scale).tolist(),
                offset=((offset-(mu/sd)@proj)/scale).tolist(), distinct=bool(distinct))


def burst_check(features, params):
    scores = (features[:, :-1]@params["projection"]+params["offset"]).reshape(-1, 2, 2).max(2)
    strength = scores[:, 0]-scores[:, 1]
    # Near-Gaussian noise and weak, stationary impacts can align by chance.
    impulsive = features[:, 47] > 4.
    return (impulsive & (strength > .25) & params["distinct"],
            impulsive & (features[:, -1] > 30.) & (strength > -.25))


def mix_burst(logits, features, orders):
    inner, _, outer = orders["race"]
    mask = logits.argmax(1) == outer
    if not mask.any():
        return logits
    mode, phase = burst_check(features[mask], orders["burst47"])
    mask[mask] = mode | phase
    # Only the race pair competes in this check. No normal or rolling
    # element diagnosis can be changed by the binary expert.
    logits[mask, inner] = logits[mask, outer]+.2*orders["separation"]
    return logits


def features(signal, stats, counts=None):
    if signal.ndim == 1:
        x = signal - signal.mean()
        power = np.abs(np.fft.rfft(x)[1:]) ** 2
        if len(x) == 1024:
            envelope = modulation(x*x)
            energy = np.r_[power.reshape(64, -1).sum(1), envelope]
        else:
            energy = power.reshape(128, -1).sum(1)
        return np.log(energy + 1e-12)
    from flight import observe as c_features
    return c_features(signal, stats, counts)


def splits(meta, data, state):
    task = meta["profile"]
    args = (meta["task"], meta["classes"], meta["paths"])
    stats = {"gram": np.zeros((26, 26)), "rhs": np.zeros((26, 2))} if task == "C" else None
    def cache(name):
        if task == "A":
            return state / (name + "-cwru-v43.npz")
        return state / (name + "-ims-v5.npz") if task == "B" else None
    train = TrainingSplit(read_dataset(data.train_path, *args, extend=True, stats=stats, cache=cache("train")))
    val = read_dataset(data.validation_path, *args, extend=True, cache=cache("val"))
    if not set(train["ids"]).isdisjoint(val["ids"]):
        raise ValueError("overlapping public splits")
    train["condition"] = stats
    for split in (train, val):
        if split["x"].shape[1] != len(meta["paths"]) + WIDTH[task] or not np.isfinite(split["x"]).all():
            raise ValueError("incompatible signal features")
    return train, val


def inputs(meta, split):
    if "signal_v5" in meta:
        return split
    return dict(split, x=split["x"][:, :len(meta["paths"])])


def design(x, task, head):
    z = x[:, -WIDTH[task]:]
    if task == "A" and head.get("relative_spectrum"):
        # Sensor gain adds different constants to log power and log envelope.
        a, b = z[:, :64], z[:, 64:]
        return np.column_stack((a-a.mean(1, keepdims=True), b-b.mean(1, keepdims=True)))
    if task == "C":
        return z[:, -1:] - z[:, :-1] @ np.asarray(head["beta"])[:, None]
    return z


def kernel(z, head):
    delta = z - np.asarray(head["centers"])[None, :]
    return np.exp(-head["spec"]["gamma"] * delta**2)


def _cwru_penalty(x, scale):
    """Training-only cost for predictions sensitive to gain tilt or speed.

    Approximate weak speed changes by interpolating the powers inside
    each spectral family. Penalize logit *changes*, keeping the original
    observations, target means and feature centers for the actual fit.
    """
    safe = np.maximum(scale, .05)
    slope = np.zeros(x.shape[1])
    slope[:64] = np.linspace(-1., 1., 64) / safe[:64]
    cost = len(x) * .30**2 * np.outer(slope, slope)
    for rate in (.98, 1.02):
        delta = np.empty_like(x)
        for sl in (slice(0, 64), slice(64, 96)):
            values = x[:, sl]
            width = values.shape[1]
            pos = np.clip((np.arange(width) + .5)*rate - .5, 0., width-1)
            lo = pos.astype(int)
            hi = np.minimum(lo + 1, width-1)
            # Interpolate in power space. An arbitrary reference per row
            # cancels when we recenter the two log spectra separately.
            power = np.exp(values - values.max(1, keepdims=True))
            f = pos - lo
            shifted = np.log(np.maximum((1.-f)*power[:, lo] + f*power[:, hi], 1.e-300))
            delta[:, sl] = shifted - shifted.mean(1, keepdims=True) - values
        delta /= safe
        cost += .025 * (delta.T @ delta)
    return cost


def _modes(x, labels, classes):
    """Learn two spectral modes of each diagnosis, without device IDs."""
    centers, residuals = [], []
    for label in range(classes):
        a = x[labels == label]
        centered = a - a.mean(0)
        # Median split along the dominant direction within this class.
        direction = centered[np.argmax(np.einsum("ij,ij->i", centered, centered))]
        for _ in range(5):
            score = centered @ direction
            direction = (score @ centered) / max(np.linalg.norm(score), 1.e-9)
        part = np.argsort(score, kind="stable")[:len(a)//2]
        left = np.zeros(len(a), bool)
        left[part] = True
        for _ in range(5):
            u, v = a[left].mean(0), a[~left].mean(0)
            group = a @ (u-v) >= .5*((u-v) @ (u+v))
            if min(group.sum(), len(group)-group.sum()) < 3 or np.array_equal(group, left):
                break
            left = group
        for block in (a[left], a[~left]):
            mean = block.mean(0)
            centers.append(mean)
            residuals.append(block-mean)
    # Whiten by the variation *inside* a mode. Envelope bins are noisier
    # than power bands and do not provide a second independent signal.
    e = np.vstack(residuals)
    gram = e.T @ e/len(e) + .5*np.eye(x.shape[1])
    centers = np.stack(centers)
    factor = np.ones(x.shape[1])
    factor[64:] = .45
    projection = factor[:, None]*np.linalg.solve(gram, (centers*factor).T)
    offset = -.5*(centers*projection.T).sum(1)
    return dict(projection=projection.tolist(), offset=offset.tolist())


def mode_logits(x, projection, offset):
    """Common quadratic terms cancel, so prediction uses a small linear map."""
    score = x @ projection + offset
    best = score.reshape(len(x), -1, 2).max(2)
    best -= best.mean(1, keepdims=True)
    # A narrow nearest-mode margin must stay weak. Cap the output
    # variation on remote spectra to keep the ridge head influential.
    spread = np.sqrt(np.mean(best*best, axis=1, keepdims=True))
    return .4*best/np.maximum(40., spread)


def _contrast(x):
    z = x-x.mean(1, keepdims=True)
    return z/np.maximum(1.e-9, np.sqrt((z*z).mean(1, keepdims=True)))


def _orders(x):
    env = x[:, 80:]
    return _contrast(np.exp(env-env.max(1, keepdims=True)))


def _fit_orders(x, labels, count, logits):
    """Fit a separate discriminant for unfamiliar resonance patterns."""
    p = _orders(x)
    centers = np.stack([p[labels == i].mean(0) for i in range(count)])
    err = p-centers[labels]
    gram = err.T@err/len(p) + max(1.e-8, np.mean(err*err))*np.eye(p.shape[1])
    projection = np.linalg.solve(gram, centers.T)
    offset = -.5*(centers*projection.T).sum(1)
    # Compare confidence to typical class separation in the training set.
    gaps = np.diff(np.sort(logits)[:, -2:], axis=1)
    order_gaps = np.diff(np.sort(p@projection+offset)[:, -2:], axis=1)
    return dict(projection=projection.tolist(), offset=offset.tolist(),
                separation=max(.1, float(np.median(gaps))),
                order_gap=max(.1, float(np.median(order_gaps))))


def _race_contrast(x, logits, mixed, margin, physical, strength, separation, race, carrier=None, harmonics=None):
    """Resolve competing resonances using the periodicity of strong impacts."""
    inner, ball, outer = race
    predicted = logits.argmax(1)
    use = (margin < .9) & ((predicted == inner) | (predicted == outer) | (predicted == ball))
    # Carrier shifts can make the spectral classifier overconfident.
    # Admit a conflicting inner-race order for an independent check,
    # never allowing this path to re-enable the low-margin classifier.
    witness = (physical.argmax(1) == inner) & (strength > 1.75)
    witness &= ~use
    if harmonics:
        use |= witness
    if not use.any():
        return mixed
    # At 12 kHz and 1024 samples, the approximate outer and inner race
    # orders near 105 and 160 Hz fall at bins 9 and 13-14. Compare the
    # resolved, bounded spectral energies. The common reference cancels.
    env = x[use, 64:]
    energy = np.exp(env-env.max(1, keepdims=True))
    low = energy[:, 16:]
    total = low.sum(1).clip(min=1.e-30)
    contrast = (low[:, 12]+low[:, 13]-low[:, 8])/total
    # Suppress accidental peaks on diffuse, weakly impulsive waveforms.
    # Ball and inner signatures overlap. Require the independently fitted
    # envelope head to favor inner before reconsidering a ball diagnosis.
    ratio = energy[:, :16].sum(1)/total
    rolling = predicted[use] == ball
    uncertain = (predicted[use] == inner) | rolling | (predicted[use] == outer)
    confirm = (physical[use].argmax(1) == inner)*np.clip((strength[use]-1.25)*2., 0., 1.)
    amplitude = np.where(rolling, confirm*np.clip((ratio-14.)/4., 0., 1.),
                         np.clip((ratio-24.)/8., 0., 1.))
    gain = uncertain*6.*separation*np.clip((.9-margin[use])*5., 0., 1.)*amplitude
    mixed[use, inner] += gain*np.maximum(0., contrast)
    mixed[use, outer] += gain*np.maximum(0., -contrast)*(~rolling)
    if carrier:
        # Reuse the high-frequency power spectrum. Its moments in 8-bin
        # bands are invariant to sensor gain. No additional FFT or fit.
        spectrum = x[use, 20:64]
        power = np.exp(spectrum - spectrum.max(1, keepdims=True))
        power /= power.sum(1, keepdims=True)
        band = np.arange(20, 64)+.5
        center = power @ band
        width = np.sqrt(np.maximum(0., power @ (band*band)-center*center))

        def ramp(z):
            return np.clip(z, 0., 1.)

        # Diffuse, high-frequency resonance with mild impulsivity supports
        # a weak outer race. At high impulsivity require the outer order.
        broad = ramp((center-36.)/1.5)*ramp((width-4.5)/.7)
        weak = broad*ramp((27.-ratio)/7.)*ramp((.85-margin[use])*4.)
        strong = ramp((-contrast-.08)/.15)*ramp((ratio-24.)/12.)*ramp((width-3.25)/.7)

        # Inner race has both impulsive wide-band and narrow resonance
        # modes. In the former use additional envelope modulation terms.
        modulation = (low[:, 5]+low[:, 7]-low[:, 2])/total
        wide = ramp((contrast+.35*modulation-.025)/.20)*ramp((ratio-28.)/20.)*ramp((width-4.)/.7)
        narrow = (ramp((contrast-.17)/.15)*ramp((ratio-7.)/5.)*
                  ramp((33.-center)/.9)*ramp((3.8-width)/.7))

        # Protect rolling elements when neither race order stands out.
        roll = (ramp((.18-abs(contrast))/.12)*ramp((4.5-width)/.75)*
                ramp((36.-center)/1.25)*ramp((ratio-10.)/8.))
        scale = uncertain*separation*ramp((.9-margin[use])/.2)
        mixed[use, outer] += scale*(1.8*weak+.85*strong)
        mixed[use, inner] += scale*(wide+1.3*narrow)
        mixed[use, ball] += scale*.25*roll
        if harmonics:
            # The raw squared envelope preserves impulse harmonics. Its
            # four-bin bands 4, 7 and 11 cover the inner-race fundamental
            # and its next two harmonics. Compare outer-race bands 3, 5, 6.
            raw = energy[:, :16]
            peaks = (raw[:, 3]+raw[:, 6]+raw[:, 10]-raw[:, 2]-raw[:, 4]-raw[:, 5])
            peaks /= raw.sum(1).clip(min=1.e-30)
            line = ramp((3.65-width)/.75)*ramp(32.8-center)*ramp((ratio-8.)/5.)
            line *= ramp((peaks-.05)/.20)
            # At wider resonances use clipped shaft sidebands and the
            # absolute share of the inner order to reject a single spike.
            shoulder = (low[:, 5]+low[:, 7])/total
            share = (low[:, 12]+low[:, 13])/total
            spread = ramp((ratio-40.)/16.)*ramp((width-4.)/.8)
            spread *= ramp((contrast+.03)/.07)*ramp((shoulder-.07)/.1)*ramp((share-.06)/.05)
            outer_vote = ramp((-contrast-.04)/.12)*ramp((ratio-18.)/9.)*ramp((width-3.4)/.7)
            gain = uncertain*separation*ramp((.9-margin[use])/.15)
            mixed[use, inner] += gain*(.85*line+.9*spread)
            mixed[use, outer] += gain*outer_vote*(~rolling)

            # Strong corroboration can also overturn an apparently normal
            # signal. Require agreement from independent clipped orders
            # and a resolved harmonic comb or repetitive impulsive sidebands.
            coherent = ramp((peaks-.10)/.06)*ramp((ratio-13.)/3.)
            repetitive = ramp((ratio-45.)/15.)*ramp((shoulder-.12)/.08)
            check = ramp((contrast-.10)/.07)*ramp((strength[use]-1.25)/.50)
            boost = witness[use]*check*np.maximum(coherent, repetitive)
            mixed[use, inner] += 1.5*separation*boost
    return mixed


def mix_orders(x, logits, projection, offset, separation, order_gap, race=None, carrier=None, harmonics=None):
    # Standard mixing requires a weak primary decision. Only the supervised
    # order witness below can challenge a confident primary diagnosis.
    # The two fitted margins normalize the optional race check as well.
    margin = np.diff(np.sort(logits)[:, -2:], axis=1)
    if not harmonics and not (margin < (.9 if race else .75)*separation).any():
        return logits
    weight = .8*np.clip((.75-margin/separation)/.25, 0., 1.)
    physical = _orders(x)@projection + offset
    evidence = np.diff(np.sort(physical)[:, -2:], axis=1)/order_gap
    weight *= np.clip((evidence-2.)/.25, 0., 1.)
    centered = logits-logits.mean(1, keepdims=True)
    scale = np.sqrt((centered*centered).mean(1, keepdims=True))
    mixed = logits+weight*(scale*_contrast(physical)-centered)
    if race:
        mixed = _race_contrast(x, logits, mixed, margin[:, 0]/separation,
                               physical, evidence[:, 0], separation, race, carrier, harmonics)
    return mixed


def fit(parent, train, spec):
    if not isinstance(train, TrainingSplit):
        raise ValueError("fitting requires a verified training split")
    task = parent.meta["profile"]
    if task != "A":
        import drift
        return drift.fit(parent, train, spec)
    if spec not in PLANS[task].values():
        raise ValueError("unknown readout")
    child = deepcopy(parent)
    head = dict(spec=spec, train=train["sha256"], relative_spectrum=True, layout="bounded")
    if task == "C":
        stats = train["condition"]
        head["beta"] = np.linalg.solve(stats["gram"] + .001*np.eye(26), stats["rhs"]).tolist()
    x = design(train["x"], task, head)
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-9)
    z = (x - mean) / scale
    y = train["y"]
    if task == "A":
        y = np.eye(len(parent.meta["classes"]))[y]
    else:
        head["max_rul"] = float(y.max())
    bias = y.mean(0)
    if task == "C":
        head["centers"] = z[:, 0].tolist()
        weights = np.linalg.solve(kernel(z, head) + .1*np.eye(len(z)), y - bias)
    else:
        penalty = spec["ridge"] if task == "A" else spec["penalty"] * z.size
        gram = z.T @ z + penalty*np.eye(z.shape[1])
        if task == "A" and y.sum(0).min() >= 8:
            gram += _cwru_penalty(x, scale)
            head["spectral_penalty"] = "tilt_speed_v41"
            head["modes"] = _modes(x, train["y"], y.shape[1])
        weights = np.linalg.solve(gram, z.T @ (y-bias))
    if "modes" in head:
        logits = z@weights+bias+mode_logits(x, **head["modes"])
        head["orders"] = _fit_orders(x, train["y"], y.shape[1], logits)
        classes = list(parent.meta["classes"])
        if set(classes) == {"Normal", "Inner", "Ball", "Outer"}:
            head["orders"]["race"] = [classes.index(k) for k in ("Inner", "Ball", "Outer")]
            head["orders"]["carrier"] = True
            head["orders"]["harmonics"] = True
            if train["x"].shape[1] == 102+BURST:
                extra = _fit_burst(train["x"][:, 6:-96], train["y"], head["orders"]["race"])
                if extra is not None:
                    head["orders"]["burst47"] = extra
    head.update(mean=mean.tolist(), scale=scale.tolist(), bias=bias.tolist(), weights=weights.tolist())
    child.meta["signal_v5"] = head
    return child


def predict_head(meta, x):
    task, head = meta["profile"], meta["signal_v5"]
    valid = (len(meta["paths"])+WIDTH[task],)
    if task == "A":
        valid = (102, 102+BURST)
    if x.ndim != 2 or x.shape[1] not in valid or not np.isfinite(x).all():
        raise ValueError("missing signal features")
    raw = design(x, task, head)
    z = (raw - head["mean"]) / head["scale"]
    output = (kernel(z, head) if task == "C" else z) @ head["weights"] + head["bias"]
    if task == "A":
        if "modes" in head:
            output += mode_logits(raw, **head["modes"])
        if "orders" in head:
            orders = head["orders"]
            output = mix_orders(raw, output, **{k: v for k, v in orders.items() if k != "burst47"})
            # A legacy 102-column batch lacks waveform evidence.
            if "burst47" in orders and x.shape[1] == 102+BURST:
                output = mix_burst(output, x[:, 6:-96], orders)
        p = np.exp(output - output.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)
    return np.clip(output, 0, head["max_rul"])


def menu(meta, train_hash, metrics, recent, number):
    task = meta["profile"]
    head = meta.get("signal_v5", {})
    same = head.get("train") == train_hash
    opts = {k: v for k, v in PLANS[task].items() if not same or head.get("spec") != v}
    if same or (task == "A" and metrics["macro_f1"] == 1):
        opts["A8"] = None
    if task == "A":
        error = [v["recall"] for v in metrics["by_label"].values()]
    else:
        error = [metrics["bias"], metrics["low_rul"]["bias"]]
    obs = dict(task=task, signal=METHOD[task], round=number, val=metrics.get("rmse", metrics.get("macro_f1")),
               **{"recall" if task == "A" else "bias_all_low": error},
               refit=not same, choices=opts)
    if recent:
        last = recent[-1]
        obs["last"] = [last["choice"], last["accepted"], last["gain_vs_parent"]]
    return opts, obs

def measure(model, val):
    """Use class recall or RUL quintiles as observable proxies, never as hidden stages."""
    if val.get("projected"):
        import drift
        return drift.measure(model, val)
    data = inputs(model.meta, val)
    if model.meta.get("signal_v5", {}).get("student"):
        import drift
        serving = drift.project(model, data["x"], serving=True)
        mask = val.get("new", np.zeros(len(data["y"]), dtype=bool))
        return drift.measure(model, dict(val, x=serving, new=mask, projected=True))
    result = score(model, data)
    if "macro_f1" in result:
        result["worst_loss"] = 1 - min(v["recall"] for v in result["by_label"].values() if v["n"])
    else:
        y = data["y"]
        errors = model.predict(data["x"]) - y
        groups = np.array_split(np.argsort(y, kind="stable"), min(5, len(y)))
        result["rul_rmse"] = [float(np.sqrt(np.mean(errors[idx]**2))) for idx in groups]
        result["worst_loss"] = max(result["rul_rmse"])
    return result


def guard(parent, child):
    # Prevent a small average improvement from hiding a large worst-group regression.
    tolerance = .02 if "macro_f1" in parent else .02 * parent["worst_loss"]
    return child["worst_loss"] <= parent["worst_loss"] + tolerance
