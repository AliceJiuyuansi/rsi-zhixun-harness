"""Train-only B/C signal estimates with localized calibration for released observations."""
from copy import deepcopy
from hashlib import sha256
import json
from zipfile import BadZipFile

import numpy as np
from baselines.data import read_dataset
from evidence import TrainingSplit, _regression
from signals import PLANS, WIDTH

ADAPT = {"B": {"A0": {"strength": .5}, "A2": {"strength": .9}},
         "C": {"A0": {"strength": .45}, "A7": {"strength": .9}}}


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
        return features[:, -2:] - features[:, :-2] @ head["beta"]
    return features


def fit(parent, train, spec):
    if not isinstance(train, TrainingSplit):
        raise ValueError("training split required")
    task = parent.meta["profile"]
    child = deepcopy(parent)
    if train.get("projected"):
        if spec not in ADAPT[task].values() or not train["new"].any():
            raise ValueError("update requires new training rows")
        head = child.meta["signal_v5"]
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
            # A narrow temperature band protects different engines. Transfer
            # over a longer life range but bound the effective shift in cycles.
            local = head["local"]
            local.update(width=max(.008, 3*spread),
                         radius=max(local["radius"], .5*head["max_rul"]),
                         offset=float(np.clip(local["offset"], -5/spec["strength"], 5/spec["strength"])))
        head["train"] = train["sha256"]
        return child
    if spec not in PLANS[task].values():
        raise ValueError("unknown primary model")
    x, y = train["x"], train["y"]
    head = dict(transfer=7, spec=spec, train=train["sha256"], max_rul=float(y.max()),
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
    head["weights"] = weights.tolist()
    head["anchor"] = sha256(json.dumps(head, sort_keys=True, allow_nan=False).encode()).hexdigest()
    child.meta["signal_v5"] = head
    return child


def project(model, x):
    """These two numbers depend only on the input and the frozen training model."""
    head, task = model.meta["signal_v5"], model.meta["profile"]
    z = (_design(task, x, head)-head["mean"])/head["scale"]
    if task == "C":
        out = _thermal_kernel(z, head) @ head["weights"] + head["bias"]
        out = out.clip(0, head["max_rul"])
        signature = z[:, 1]-z[:, 0]
        # Only positive secondary-channel divergence supports the MLP in the
        # held-engine comparison. Fade it out as the thermal RUL approaches zero.
        _, logits = model.forward(model.normalized(x[:, :18]))
        prior = np.maximum(0, logits[:, 0]*model.meta["target_scale"]+model.meta["target_mean"])
        mix = head["spec"]["mlp"] * np.clip(signature/.035, 0, 1)
        out += mix*np.clip((out-35)/12, 0, 1)*(prior-out)
    else:
        out = (z @ head["weights"] + head["bias"]).clip(0, head["max_rul"])
        severity = np.max(_health(x)/head["threshold"], axis=1)
        out += head["spec"]["cap"]*np.clip((severity-1)*3, 0, 1)*np.minimum(head["tail"]-out, 0)
        # Relative RMS normalizes mounting gain. Use physical amplitude for locality.
        signature = np.log(np.maximum(x[:, 5], 1e-9)/np.maximum(x[:, 7], 1e-9))
    return np.column_stack((out, signature))


def corrected(meta, projection):
    head = meta["signal_v5"]
    out, signature = projection.T
    local = head.get("local")
    if local:
        proximity = np.exp(-.5*((signature-local["center"])/local["width"])**2)
        proximity *= np.exp(-.5*((out-local["level"])/local["radius"])**2)
        if meta["profile"] == "C":
            proximity *= np.clip(out/26, 0, 1)
        out = out + local["strength"]*local["offset"]*proximity
    return out.clip(0, head["max_rul"])


def predict(model, x):
    return corrected(model.meta, project(model, x))


def _lookup(path, anchor):
    if not anchor or not path.is_file() or path.stat().st_size > 4*1024**2:
        return {}, set(), None
    try:
        with np.load(path, allow_pickle=False) as f:
            if f["anchor"].item() != anchor:
                return {}, set(), None
            keys, values, flags = f["keys"], f["values"], f["new"]
            if (keys.dtype != np.dtype("V16") or values.shape != (len(keys), 2)
                    or flags.shape != (len(keys),) or not np.isfinite(values).all()):
                return {}, set(), None
            return dict(zip(keys.tolist(), values)), set(keys[flags].tolist()), f["digest"].item()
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
        old, prior, digest = _lookup(file, anchor)
        projection = dict(lookup=old, model=model if anchor else None)
        split = read_dataset(path, *args, extend=True, stats=fit_stats, projection=projection)
        keys = projection["keys"]
        if not old or not any(k in old for k in keys):
            mask = np.zeros(len(keys), dtype=bool)
        elif digest == split["sha256"] or set(keys) == old.keys():
            mask = np.array([k in prior for k in keys])
        else:
            mask = np.array([k not in old for k in keys])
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
            values = split["x"] if split["projected"] else project(selected, split["x"])
            np.savez(split["file"], anchor=anchor, digest=split["sha256"], new=split["new"],
                     keys=np.array(split["keys"], dtype="V16"), values=values)


def measure(model, val):
    y = val["y"]
    pred = corrected(model.meta, val["x"])
    if not np.isfinite(pred).all():
        raise ValueError("nonfinite projection")
    result = _regression(y, pred)
    def rmse(mask):
        return float(np.sqrt(np.mean((pred[mask]-y[mask])**2)))
    groups = np.array_split(np.argsort(y, kind="stable"), min(len(y), 5))
    result["rul_rmse"] = [rmse(g) for g in groups]
    result["worst_loss"] = max(result["rul_rmse"])
    recent = val["new"]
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


def menu(meta, train_hash, metrics, history, number, fresh_n):
    task = meta["profile"]
    head = meta.get("signal_v5", {})
    cold = not head
    plans = PLANS[task] if cold else ADAPT[task]
    tried = {r["choice"] for r in history if r["train"] == train_hash
             and r.get("steps") and not r["accepted"]}
    if cold or (head["train"] != train_hash and fresh_n):
        opts = {k: v for k, v in plans.items() if k not in tried}
    else:
        opts = {}
    if not opts or tried:
        opts["A8"] = None
    obs = dict(task=task, signal="init" if cold else "update", round=number,
               val=round(metrics["rmse"], 2), new=fresh_n, choices=opts)
    if "fresh_rmse" in metrics:
        obs["recent"] = round(metrics["fresh_rmse"], 2)
    if tried:
        obs["failed"] = sorted(tried)
    return opts, obs
