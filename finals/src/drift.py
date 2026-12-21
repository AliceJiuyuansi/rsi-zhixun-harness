"""Train-only B/C signal estimates with localized calibration for released observations."""
from copy import deepcopy
from hashlib import sha256
import json
from zipfile import BadZipFile

import numpy as np
import adaptation
from forward_gate import assess as forward_review
from baselines.data import read_dataset
from evidence import TrainingSplit, _regression
from signals import PLANS, WIDTH

ADAPT = {"B": {"A0": {"strength": .75}, "A2": {"strength": .9}},
         "C": {"A0": {"strength": .45, "method": "shift"},
               "A7": {"strength": .9, "method": "envelope"}}}


def updates(task, head, count):
    if task == "B" and head.get("bearing"):
        from bearing_v31 import UPDATE
        return UPDATE
    if task == "C" and head.get("transfer") in (29, 30):
        from device_state import UPDATE
        return UPDATE if "life" in head else {k: v for k, v in UPDATE.items() if k != "A1"}
    if task == "C" and head.get("transfer") == 24:
        from life_state import UPDATE
        return UPDATE
    choices = ADAPT[task]
    if task == "C" and head.get("trajectories"):
        return {"A7": choices["A7"], "A0": choices["A0"]} if count >= 4 else {"A0": choices["A0"]}
    if task == "C" and head.get("revision") == 14 and head.get("consensus") and count >= 4:
        if head.get("plateau"):
            choices = dict(choices, A7=dict(method="envelope", strength=.95))
            if (head.get("fleet") or {}).get("response"):
                choices["A6"] = dict(method="glide", strength=.95)
            if head.get("fleet") and not head.get("bank"):
                choices["A4"] = dict(method="window", strength=.95)
        return {**choices,
                "A2": dict(method="blend", strength=.55, cold=.65, history=.7),
                "A3": dict(method="pace", strength=.85, cold=.15, history=.25)}
    return choices


def _health(x):
    # Recent amplitude relative to healthy RMS, kurtosis and crest factor.
    return np.column_stack((x[:, 6]*x[:, 7]/np.maximum(x[:, 5], 1e-9), x[:, 2], x[:, 0]))


def _thermal_kernel(z, head):
    centers = np.asarray(head["centers"]).T
    # Beyond the observed range the RBF would otherwise revert to the mean.
    z = np.clip(z, head["lower"], head["upper"])
    kernel = np.exp(-head["spec"]["gamma"]*(z[:, :, None]-centers)**2)
    return .75*kernel[:, 0] + .25*kernel[:, 1]


def _design(task, x, head):
    width = WIDTH[task]
    if x.ndim != 2 or x.shape[1] != width + (8 if task == "B" else 18) or not np.isfinite(x).all():
        raise ValueError("invalid transfer input")
    features = x[:, -width:]
    if task == "C":
        return features[:, 26:28] - features[:, :26] @ head["beta"]
    return features


def fit(parent, train, spec):
    if not isinstance(train, TrainingSplit):
        raise ValueError("training split required")
    if parent.meta["profile"] == "C":
        import life_state
        if (parent.meta.get("signal_v5", {}).get("transfer") != 24
                and spec not in life_state.INITIAL.values()):
            import device_state
            return device_state.fit(parent, train, spec)
        return life_state.fit(parent, train, spec)
    half = None
    if (parent.meta["profile"] == "B" and not train.get("projected")
            and spec == PLANS["B"]["A2"]):
        x, y = train["x"], train["y"]
        # Use order solely to form a forward holdout inside the training split.
        cut = 4 * len(y) // 5
        if 0 < cut < len(y):
            prefix = TrainingSplit(x=x[:cut], y=y[:cut],
                                   sha256=sha256(x[:cut].tobytes()+y[:cut].tobytes()).hexdigest())
            probe = _fit(parent, prefix, spec)
            half = .5 * float(np.mean(predict(probe, x[cut:]) - y[cut:]))
    return _fit(parent, train, spec, half)


def _fit(parent, train, spec, half=None):
    task = parent.meta["profile"]
    child = deepcopy(parent)
    if train.get("projected"):
        if spec not in updates(task, parent.meta["signal_v5"], int(train["new"].sum())).values() or not train["new"].any():
            raise ValueError("update requires new training rows")
        head = child.meta["signal_v5"]
        if task == "B" and head.get("bearing"):
            from bearing_v31 import fit as advance
            return advance(parent, train, spec)
        if head.get("transfer") == 9:
            if task == "C":
                head.pop("scale_readout", None)
            adaptation.calibrate(task, head, train, spec)
            if task == "C" and head.get("cohort") and not parent.meta["signal_v5"].get("bank"):
                from cohort import fit_scale
                scale = fit_scale(head, train, spec)
                if scale:
                    head["scale_readout"] = scale
            return child
        # Compatibility with historical checkpoints without a correction bank.
        p, signature = train["x"][train["new"]].T
        err = train["y"][train["new"]] - p
        limit = .32 * head["max_rul"]
        center = float(np.median(signature))
        spread = float(np.median(abs(signature-center)))
        # Re-estimate against the frozen signal model. Do not compound previous corrections.
        head["local"] = dict(center=center, width=max(.035 if task == "B" else .018, 3*spread),
                             level=float(np.median(p)), radius=max(.14*head["max_rul"],
                             2.5*float(np.median(abs(p-np.median(p))))),
                             offset=float(np.clip(np.median(err), -limit, limit)),
                             strength=spec["strength"])
        if task == "C":
            # With at least four new observations, require a supermajority
            # before extending the downward limit. Never magnify an increase.
            consistent = len(err) >= 4 and np.mean(err < 0) >= .75
            lower = -10 if consistent else -5
            power = spec["strength"]
            local = head["local"]
            local.update(width=float(np.clip(spread, .006, .025)),
                         radius=max(local["radius"], .5*head["max_rul"]),
                         offset=float(np.clip(local["offset"], lower/power, 5/power)),
                         downward_limit=-lower)
        head["train"] = train["sha256"]
        return child
    if spec not in PLANS[task].values():
        raise ValueError("unknown primary model")
    x, y = train["x"], train["y"]
    head = dict(transfer=9, spec=spec, train=train["sha256"], max_rul=float(y.max()),
                bias=float(y.mean()))
    if task == "C":
        stats = train["condition"]
        beta = np.linalg.solve(stats["gram"]+.001*np.eye(26), stats["rhs"])
        head["beta"] = beta.tolist()
    raw = _design(task, x, head)
    mean, scale = raw.mean(0), raw.std(0).clip(1e-9)
    z = (raw-mean)/scale
    head.update(mean=mean.tolist(), scale=scale.tolist())
    if task == "C":
        # One composite candidate. Continue its inherited MLP only on training rows.
        head["initial"] = {k: v.tolist() for k, v in parent.params.items()}
        child.fit(x[:, :18], y, 2)
        head.update(centers=z.tolist(), lower=z.min(0).tolist(), upper=z.max(0).tolist(),
                    prior_sha256=sha256(b"".join(child.params[k].tobytes()
                                                 for k in sorted(child.params))).hexdigest())
        weights = np.linalg.solve(_thermal_kernel(z, head)+.1*np.eye(len(y)), y-y.mean())
    else:
        health = _health(x)
        threshold = np.maximum(np.quantile(health, .9, axis=0), 1e-9)
        tail = np.max(health/threshold, axis=1) >= 1
        head.update(threshold=threshold.tolist(), tail=float(y[tail].mean() if tail.any() else y.mean()))
        weights = np.linalg.solve(z.T@z+spec["penalty"]*z.size*np.eye(z.shape[1]), z.T@(y-y.mean()))
    # A zero gas block in any training flight leaves the thermal A7 head intact.
    if task == "C" and spec.get("fleet") and x[:, 46:81].any(axis=1).all():
        import c_inverse
        head["inverse_c"] = c_inverse.fit(x[:, 46:81], train["condition"], y)
        head.update(plateau=True, consensus=True, revision=14, gradual=True, signed=True)
        head["healthy_q98"] = float(np.quantile(y, .98))
        head["support"] = adaptation.fit_support(x[:, 46:81], head["inverse_c"])
        import fleet
        head["fleet"] = fleet.fit(head, train, z)
        if (head.get("fleet") or {}).get("curves"):
            head["trajectories"] = len(head["fleet"]["curves"]["maps"])
            head["cold_readout"] = True
            from cohort import fit_health
            head["cohort"] = fit_health(head, train, z)
        bias = adaptation.fit_transfer(z, x[:, 46:81], y, head)
        if bias is not None:
            head["transfer_bias"] = bias
    if half is not None:
        head["forward_half"] = half
    if task == "B":
        head["bearing"] = True
    head["weights"] = weights.tolist()
    head["anchor"] = sha256(json.dumps(head, sort_keys=True, allow_nan=False).encode()).hexdigest()
    child.meta["signal_v5"] = head
    return child


def _thermal_blend(thermal, signature, prior, initial, mix):
    """Use the incoming network as a one-sided guard on high life estimates."""
    positive = np.clip(signature/.035, 0, 1)*np.clip((thermal-35)/12, 0, 1)
    estimate = thermal + mix*positive*(prior-thermal)
    # Strong negative divergence was ignored by the earlier positive gate.
    negative = np.clip((-signature-.030)/.012, 0, 1)*np.clip((thermal-30)/15, 0, 1)
    # In the transition band rely on the initial estimate only if it is low.
    transition = np.clip((signature-.005)/.012, 0, 1)*np.clip((.030-signature)/.015, 0, 1)
    transition *= .8*np.clip((thermal-28)/15, 0, 1)*np.clip((50-initial)/8, 0, 1)
    return estimate + (negative+transition)*np.minimum(initial-estimate, 0)


def project(model, x, *, serving=False):
    """Frozen reference and signature, plus a cold-only forecast for C fusion."""
    head, task = model.meta["signal_v5"], model.meta["profile"]
    if task == "C" and head.get("transfer") in (29, 30):
        import device_state
        if serving and head.get("student"):
            import distill_v32
            return distill_v32.validation(model, x)
        return device_state.project(model, x)
    if task == "C" and head.get("transfer") == 24:
        import life_state
        return life_state.project(model, x)
    if "inverse_c" in head:
        import c_inverse
        head = c_inverse.thermal_arrays(model, head)
    z = (_design(task, x, head)-head["mean"])/head["scale"]
    if task == "C":
        out = _thermal_kernel(z, head) @ head["weights"] + head["bias"]
        out = out.clip(0, head["max_rul"])
        signature = z[:, 1]-z[:, 0]
        normalized = model.normalized(x[:, :18])
        _, logits = model.forward(normalized)
        start = head["initial"]
        hidden = np.tanh(normalized @ start["w1"] + start["b1"])
        initial = (hidden @ start["w2"] + start["b2"])[:, 0]
        scale, bias = model.meta["target_scale"], model.meta["target_mean"]
        out = _thermal_blend(out, signature, np.maximum(0, logits[:, 0]*scale+bias),
                             np.maximum(0, initial*scale+bias), head["spec"]["mlp"])
        if "inverse_c" in head:
            thermal = out.clip(0, head["max_rul"])
            out = c_inverse.predict(head["inverse_c"], x[:, 46:81], thermal)
            if "support" in head:
                prior = np.maximum(0, initial*scale+bias)
                out = adaptation.transport(head, x[:, 46:81], out, prior)
                if head.get("consensus"):
                    # Projections are cached across updates. The cold column
                    # must remain identical even after the bank is populated.
                    cold = adaptation.cold_consensus(dict(head, bank=[]), out, signature, thermal, prior)
                    if "transfer_bias" in head:
                        cold += adaptation.transfer_bias(head, x[:, 46:81], out)
                        cold = cold.clip(0, head["max_rul"])
                    if head.get("plateau"):
                        from wear import plateau
                        window = plateau(head, x[:, 46:81], z, out, signature, cold)
                        if head.get("fleet"):
                            from routing import route
                            curves = None
                            if head.get("trajectories"):
                                from trajectory import project_curves
                                curves = project_curves(head, x[:, 46:81], window)
                            split = head.get("cold_readout")
                            first = route(head, x, z, out, signature, cold, window, curves if split else None)
                            if split:
                                # The deployed cold expert must not move the anchor
                                # used for alignment, slopes and long-term updates.
                                base, deployed = first
                                if head.get("cohort"):
                                    from cohort import cold_estimate
                                    deployed = cold_estimate(head, x, z, out, window, curves, deployed, prior)
                                return np.column_stack((out, signature, window, base, curves, deployed))
                            if curves is not None:
                                return np.column_stack((out, signature, window, first, curves))
                            return np.column_stack((out, signature, window, first))
                        if head.get("guard"):
                            from cold_start import protect
                            guarded = protect(head, x[:, 46:81], z, out, signature, cold, window)
                            return np.column_stack((out, signature, window, guarded))
                        cold = window
                    return np.column_stack((out, signature, cold))
    else:
        out = (z @ head["weights"] + head["bias"]).clip(0, head["max_rul"])
        severity = np.max(_health(x)/head["threshold"], axis=1)
        out += head["spec"]["cap"]*np.clip((severity-1)*3, 0, 1)*np.minimum(head["tail"]-out, 0)
        # Relative RMS normalizes mounting gain. Use physical amplitude for locality.
        signature = np.log(np.maximum(x[:, 5], 1e-9)/np.maximum(x[:, 7], 1e-9))
    if task == "B" and head.get("bearing"):
        from bearing_v31 import augment
        return augment(out, signature, x)
    return np.column_stack((out, signature))


def corrected(meta, projection):
    head = meta["signal_v5"]
    if head.get("bearing"):
        from bearing_v31 import read
        return read(head, projection)
    if head.get("transfer") in (29, 30):
        import device_state
        return device_state.predict(head, projection)
    if head.get("transfer") == 24:
        import life_state
        return life_state.predict(head, projection)
    if head.get("transfer") == 9:
        return adaptation.predict(meta["profile"], head, projection)
    out, signature = projection.T
    local = head.get("local")
    if local:
        distance = np.abs(signature-local["center"])/local["width"]
        if meta["profile"] == "C":
            distance = np.maximum(0, distance-1)
        proximity = np.exp(-.5*distance**2)
        proximity *= np.exp(-.5*((out-local["level"])/local["radius"])**2)
        offset = local["strength"]*local["offset"]
        if meta["profile"] == "C":
            # Fade the extra downward allowance before the end of life.
            offset = np.maximum(offset, -5-5*np.clip((out-20)/18, 0, 1))
            proximity *= np.clip(out/18, 0, 1)
        out = out + offset*proximity
    elif meta["profile"] == "B" and "forward_half" in head:
        # Keep cached projections and every local fit on the original scale.
        out = out - head["forward_half"]
    return out.clip(0, head["max_rul"])


def predict(model, x):
    return corrected(model.meta, project(model, x))


def _lookup(path, anchor, width=2, releases=None):
    if not anchor or not path.is_file() or path.stat().st_size > 4*1024**2:
        return {}, set(), None
    try:
        with np.load(path, allow_pickle=False) as f:
            if f["anchor"].item() != anchor:
                return {}, set(), None
            keys, values, flags = f["keys"], f["values"], f["new"]
            if releases is not None:
                cohort = f["cohort"]
                bands = f["bands"]
                use = cohort > 0 if f["train_only"].item() else np.ones(len(keys), bool)
                if (cohort.shape != (len(keys),) or cohort.dtype != np.int16
                        or bands.shape != (int(use.sum()), width-3)
                        or values.shape != (len(keys), 3) or bands.dtype != np.int8):
                    return {}, set(), None
                expanded = np.zeros((len(keys), width))
                expanded[:, :3] = values
                expanded[use, 3:] = bands
                values = expanded
            if (keys.dtype != np.dtype("V16") or values.shape != (len(keys), width)
                    or flags.shape != (len(keys),) or not np.isfinite(values).all()):
                return {}, set(), None
            result = dict(zip(keys.tolist(), values)), set(keys[flags].tolist()), f["digest"].item()
            if releases is not None:
                releases.update(zip(keys.tolist(), cohort.tolist()))
            return result
    except (OSError, ValueError, KeyError, IndexError, BadZipFile, EOFError):
        return {}, set(), None


def splits(model, data, state):
    meta = model.meta
    anchor = meta.get("signal_v5", {}).get("anchor")
    args = (meta["task"], meta["classes"], meta["paths"])
    stats = None
    if meta["profile"] == "C" and not anchor:
        stats = dict(gram=np.zeros((26, 26)), rhs=np.zeros((26, 2)))
    def load(name, path, fit_stats=None):
        file = state / (name+"-projection.npz")
        head = meta.get("signal_v5", {})
        width = 4 if head.get("guard") or head.get("fleet") else 3 if head.get("consensus") else 2
        width += head.get("trajectories", 0) + int(head.get("cold_readout", False))
        if head.get("transfer") in (29, 30):
            from device_state import projection_width
            width = projection_width(head)
        elif head.get("transfer") == 24:
            from life_state import WIDTH as width
        releases = None
        if head.get("bearing"):
            from bearing_v31 import WIDTH as width
            releases = {}
        old, prior, digest = _lookup(file, anchor, width, releases)
        projection = dict(lookup=old, model=model if anchor else None, digest=digest, width=width, serving=name=="validation")
        split = read_dataset(path, *args, extend=True, stats=fit_stats, projection=projection)
        keys = projection["keys"]
        if not old or not any(k in old for k in keys):
            mask = np.zeros(len(keys), dtype=bool)
        elif digest == split["sha256"] or set(keys) == old.keys():
            mask = np.array([k in prior for k in keys])
        else:
            mask = np.array([k not in old for k in keys])
        if name == "train" and head.get("transfer") in (29, 30):
            # A rejected candidate consumes no labels. Recompute the entire
            # outstanding set from the current training file, even on reorder.
            used = set(head["consumed"])
            mask = np.array([key.hex() not in used for key in keys])
        if meta["profile"] == "B":
            # Use hashed training/validation row identities solely for release
            # accounting. No query identifiers or chronology enter inference.
            releases = releases or {}
            nxt = 1+max(releases.values()) if releases else 0
            split["cohort"] = np.array([releases.get(k, nxt) for k in keys], dtype=np.int16)
        split.update(projected=bool(anchor), new=mask, keys=keys, file=file)
        return split
    train = TrainingSplit(load("train", data.train_path, stats))
    val = load("validation", data.validation_path)
    if not set(train["ids"]).isdisjoint(val["ids"]):
        raise ValueError("overlapping splits")
    train["condition"] = stats
    return train, val


def save_projection(selected, splits):
    anchor = selected.meta.get("signal_v5", {}).get("anchor")
    if anchor:
        for split in splits:
            values = split["x"] if split["projected"] else project(
                selected, split["x"], serving=not isinstance(split, TrainingSplit))
            aux = {}
            if selected.meta["signal_v5"].get("bearing"):
                train = isinstance(split, TrainingSplit)
                groups = split["cohort"]
                bands = values[groups > 0, 3:] if train else values[:, 3:]
                aux = dict(bands=bands.astype(np.int8), cohort=groups, train_only=train)
                values = values[:, :3]
            np.savez(split["file"], anchor=anchor, digest=split["sha256"], new=split["new"],
                     keys=np.array(split["keys"], dtype="V16"), values=values, **aux)


def measure(model, val):
    return score_projection(model.meta["signal_v5"], val, corrected(model.meta, val["x"]))


def score_projection(head, val, pred):
    y = val["y"]
    if not np.isfinite(pred).all():
        raise ValueError("nonfinite projection")
    result = _regression(y, pred)
    def rmse(mask):
        return float(np.sqrt(np.mean((pred[mask]-y[mask])**2)))
    groups = np.array_split(np.argsort(y, kind="stable"), min(len(y), 5))
    result["rul_rmse"] = [rmse(g) for g in groups]
    result["worst_loss"] = max(result["rul_rmse"])
    recent = val["new"]
    if head.get("bank") and "forecast" in head["bank"][-1]:
        result["cohort_forecast"] = True
    if head.get("clock_b") or (head.get("bank") and "mix" in head["bank"][-1]):
        result["bearing_forecast"] = True
    if recent.any() and not recent.all():
        result.update(fresh_rmse=rmse(recent), historic_rmse=rmse(~recent), fresh_n=int(recent.sum()))
    return result


def gate(parent, child):
    if "fresh_rmse" not in parent:
        return child["rmse"] < parent["rmse"]
    # A recent slice can authorize a bounded trade only when it improves materially.
    stable = child["historic_rmse"] <= 1.04*parent["historic_rmse"]
    better = child["fresh_rmse"] <= parent["fresh_rmse"]*1.02 and child["rmse"] < parent["rmse"]
    recovery = (child["fresh_rmse"] < .85*parent["fresh_rmse"]
                and child["rmse"] <= 1.02*parent["rmse"]
                and parent["fresh_rmse"] > parent["historic_rmse"])
    return stable and (better or recovery)


def accept(task, parent, child):
    from signals import guard
    if task == "B" and parent.get("fresh_n", 0) >= 8:
        # A large legacy validation set can mask material progress in a new cohort.
        recovery = (child["fresh_rmse"] < .8*parent["fresh_rmse"]
                    and child["historic_rmse"] <= 1.001*parent["historic_rmse"]
                    and child["rmse"] <= 1.001*parent["rmse"])
        forecast = (child.get("bearing_forecast", False)
                    and child["fresh_rmse"] < .85*parent["fresh_rmse"]
                    and all(child[k] <= 1.005*parent[k]
                            for k in ("rmse", "historic_rmse", "worst_loss")))
        return (gate(parent, child) or recovery or forecast) and guard(parent, child)
    if task != "C" or not 0 < parent.get("fresh_n", 0) <= 4:
        return gate(parent, child) and guard(parent, child)
    # One or two labels give a noisy estimate of the next cohort. Bound the
    # trade on three independent slices and require an actual predictive change.
    if child.get("cohort_forecast"):
        # The newest validation slice describes the past cohort, not its successor.
        # Keep the tighter historical bound for a forward-looking adjustment.
        cap = max(2.5*parent["fresh_rmse"], 4*parent["historic_rmse"])
        if (child["rmse"] != parent["rmse"]
                and child["historic_rmse"] <= 1.025*parent["historic_rmse"]
                and child["rmse"] <= 1.15*parent["rmse"]
                and child["fresh_rmse"] <= cap
                and child["worst_loss"] <= 1.22*parent["worst_loss"]):
            return True
    limit = max(2*parent["fresh_rmse"], 2.5*parent["historic_rmse"])
    return (child["rmse"] != parent["rmse"]
            and child["historic_rmse"] <= 1.04*parent["historic_rmse"]
            and child["rmse"] <= 1.08*parent["rmse"]
            and child["fresh_rmse"] <= limit
            and child["worst_loss"] <= 1.10*parent["worst_loss"])


def menu(meta, train_hash, metrics, history, number, fresh_n, *, control=False):
    task = meta["profile"]
    head = meta.get("signal_v5", {})
    cold = not head
    plans = PLANS[task] if cold else updates(task, head, fresh_n)
    if cold and task == "C":
        from device_state import INITIAL as plans
    if control and task == "C":
        from device_state import COLD, COLD35, ADAPT
        if control == 38 and (cold or "life" in head):
            from device_state import menu38
            plans = menu38(head, fresh_n)
        elif control == 36 and (cold or "life" in head):
            from device_state import menu36
            plans = menu36(head, fresh_n)
        elif cold:
            plans = COLD35 if control == 35 else COLD
        elif "life" in head:
            plans = ADAPT
    tried = {r["choice"] for r in history if r["train"] == train_hash
             and r.get("steps") and not r["accepted"]}
    if cold or (head["train"] != train_hash and fresh_n):
        opts = {k: v for k, v in plans.items() if k not in tried}
    else:
        opts = {}
    opts["A8"] = None
    obs = dict(task=task, signal="init" if cold else "update", round=number,
               val=round(metrics["rmse"], 2), new=fresh_n, choices=opts)
    if "fresh_rmse" in metrics:
        obs["recent"] = round(metrics["fresh_rmse"], 2)
    if tried:
        obs["failed"] = sorted(tried)
    return opts, obs



def retry_delta(parent, trial):
    keys = ("fresh_rmse", "historic_rmse")
    if not all(parent.get(k, 0) > 0 and k in trial for k in keys):
        return None
    return [round(100*(trial[k]/parent[k]-1), 2) for k in keys]


def select_update(task, parent, child, train, before, val):
    """One fit, discrete readout selection. Never use validation to fit a shift."""
    if task == "B" and child.meta["signal_v5"].get("bearing"):
        from bearing_v31 import review
        return review(parent, child, train, before, val)
    if task == "C" and child.meta["signal_v5"].get("transfer") in (29, 30):
        import device_state
        return device_state.review(parent, child, train, before, val)
    if task == "C" and child.meta["signal_v5"].get("transfer") == 24:
        import life_state
        return life_state.review(parent, child, train, before, val)
    if task == "C" and child.meta["signal_v5"].get("scale_readout"):
        from cohort import review_scale
        return review_scale(parent, child, train, before, val)
    if task == "C" and child.meta["signal_v5"].get("alignment", {}).get("aligned"):
        from trajectory import review_update
        return review_update(parent, child, train, before, val)
    last = (child.meta["signal_v5"].get("bank") or [{}])[-1]
    window = task == "C" and last.get("mode") == "window"
    gains = (1., .6, .3, .12) if window else (1.,)
    old = parent.meta["signal_v5"]
    if window and old.get("cold_readout") and not old.get("bank") and last["center"] < 0:
        # The cold expert expires here. Avoid a large discrete jump in
        # readout strength on the same fitted candidate at the transition.
        gains = (1., .9, .8, .7, .6, .5, .4, .3, .25, .2, .15, .12)
    for gain in gains:
        if window:
            last["gain"] = gain
        after = measure(child, val)
        review = forward_review(task, parent, child, train, before, after)
        if task == "C" and any("bridge" in m.meta["signal_v5"] or "glide" in m.meta["signal_v5"]
                               or "velocity" in m.meta["signal_v5"]
                               for m in (parent, child)):
            cross_review(parent, child, train, before, after, val, review)
        if review["passed"]:
            break
    return after, review


def _persistent(model):
    from copy import copy
    view = copy(model)
    head = dict(model.meta["signal_v5"])
    head.pop("scale_readout", None)
    head.pop("bridge", None)
    head.pop("glide", None)
    head.pop("velocity", None)
    if head.get("cold_readout") and not head.get("bank"):
        head["core_only"] = True
    view.meta = dict(model.meta, signal_v5=head)
    return view


def cross_review(parent, child, train, before, after, val, review):
    """Evaluate deployment and carry-over separately on the same validation rows."""
    old, new = _persistent(parent), _persistent(child)
    a, b = measure(old, val), measure(new, val)
    carry = forward_review("C", old, new, train, a, b)
    # Temporary relief must not buy a persistent regression. Conversely,
    # expiry alone may fail the fresh gate against a transiently strong parent.
    # Bound the actual historical, worst and total changes even on recovery.
    safe = (after["rmse"] <= 1.08*before["rmse"]
            and after["worst_loss"] <= 1.10*before["worst_loss"]
            and after.get("historic_rmse", 0.) <= 1.025*before.get("historic_rmse", 0.))
    recovering = (safe and not review["risk"] and carry["passed"]
                  and carry["n"] >= 4 and max(carry["cost"]) <= 0
                  and b["rmse"] <= a["rmse"])
    stable = (carry["passed"] or (not carry["risk"] and b["rmse"] <= 1.04*a["rmse"]
              and b["worst_loss"] <= 1.08*a["worst_loss"]
              and b.get("historic_rmse", 0.) <= 1.025*a.get("historic_rmse", 0.)))
    ok = bool((review["passed"] and stable) or recovering)
    if "velocity" in child.meta["signal_v5"]:
        # A forward readout can disagree with the last release. Require a
        # full pass without it, and cap drift with it. The host still
        # re-scores the deployed child on the complete validation split.
        ok = bool(carry["passed"] and after["rmse"] <= 1.20*before["rmse"]
                  and after["worst_loss"] <= 1.40*before["worst_loss"])
    review.update(deployed=review["passed"], carry=carry["reason"],
                  raw_validation=review["validation"], validation=review["validation"] or ok,
                  persistent_rmse=[a["rmse"], b["rmse"]], passed=ok,
                  reason="pass" if ok else "carry_risk" if not stable else review["reason"])
