"""Train-only B/C signal estimates with localized calibration for released observations."""
from copy import deepcopy
from hashlib import sha256
import json
import zlib
from zipfile import BadZipFile, ZipFile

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
    head = dict(transfer=8, spec=spec, train=train["sha256"], max_rul=float(y.max()),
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


def project(model, x):
    """These two numbers depend only on the input and the frozen training model."""
    head, task = model.meta["signal_v5"], model.meta["profile"]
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
    return out.clip(0, head["max_rul"])


def predict(model, x):
    return corrected(model.meta, project(model, x))


_CORE = ("anchor", "digest", "new", "keys", "values")
_MAX_PROJECTION = 4 * 1024**2


def projection_digest(state, report):
    """Bind both B indices to SDK history, independent of optional ZIP members."""
    h = sha256()
    try:
        for name in ("train", "validation"):
            digest = report.get(name + "_sha256")
            if not isinstance(digest, str):
                return None
            h.update(digest.encode())
            path = state / (name + "-projection.npz")
            if not path.is_file() or path.stat().st_size > _MAX_PROJECTION:
                return None
            with ZipFile(path) as f:
                for key in _CORE:
                    member = f.getinfo(key + ".npy")
                    if member.file_size > _MAX_PROJECTION:
                        return None
                    h.update(sha256(f.read(member)).digest())
    except (OSError, ValueError, KeyError, BadZipFile, EOFError, RuntimeError, zlib.error):
        return None
    return h.hexdigest()


def drop_prefixes(state):
    """Repack only local B projections, without reading the optional member."""
    for path in state.glob("*-projection.npz"):
        try:
            with path.open("rb") as stream, np.load(stream, allow_pickle=False) as f:
                if "prefix" not in f.files:
                    continue
                core = {k: f[k] for k in _CORE}
        except (OSError, ValueError, TypeError, KeyError, BadZipFile, EOFError):
            continue
        np.savez(path, **core)


def _read_prefix(f, digest, keys):
    # The hint is expendable. A malformed member (including a bad CRC) must
    # never invalidate an otherwise usable row index.
    try:
        if f.zip.getinfo("prefix.npy").file_size > 1024:
            return 0, None
        field = f["prefix"]
        if field.shape == (2,) and field.dtype.kind == "U":
            size, seal = field.tolist()
            if size.isdecimal() and seal == sha256(digest.encode() + keys.tobytes()).hexdigest():
                return int(size), digest
    except Exception:
        # NumPy and zipfile expose several decoder-specific exceptions.
        pass
    return 0, None


def _lookup(path, anchor, projection):
    if not anchor or not path.is_file() or path.stat().st_size > _MAX_PROJECTION:
        return {}, set(), None
    try:
        with path.open("rb") as stream, np.load(stream, allow_pickle=False) as f:
            if f["anchor"].item() != anchor:
                return {}, set(), None
            keys, values, flags = f["keys"], f["values"], f["new"]
            if (keys.dtype != np.dtype("V16") or values.shape != (len(keys), 2)
                    or flags.shape != (len(keys),) or not np.isfinite(values).all()):
                return {}, set(), None
            digest = f["digest"].item()
            if "prefix" in f.files and isinstance(digest, str):
                projection["prefix"] = _read_prefix(f, digest, keys)
            return dict(zip(keys.tolist(), values)), set(keys[flags].tolist()), digest
    except (OSError, ValueError, TypeError, KeyError, IndexError, BadZipFile, EOFError):
        return {}, set(), None


def splits(model, data, state, *, reset=False):
    meta = model.meta
    anchor = meta.get("signal_v5", {}).get("anchor")
    args = (meta["task"], meta["classes"], meta["paths"])
    stats = None
    if meta["profile"] == "C" and not anchor:
        stats = dict(gram=np.zeros((26, 26)), rhs=np.zeros((26, 2)))
    def load(name, path, fit_stats=None):
        file = state / (name+"-projection.npz")
        projection: dict = dict(model=model if anchor else None)
        old, prior, digest = _lookup(file, None if reset else anchor, projection)
        projection["lookup"] = old
        split = read_dataset(path, *args, extend=True, stats=fit_stats, projection=projection)
        keys = projection["keys"]
        if not old or not any(k in old for k in keys):
            mask = np.zeros(len(keys), dtype=bool)
        elif digest == split["sha256"] or set(keys) == old.keys():
            mask = np.array([k in prior for k in keys])
        else:
            mask = np.array([k not in old for k in keys])
        if anchor and meta["profile"] == "B":
            # Unique row IDs make a full hit on all old keys a subset test.
            if old and split["cache_hits"] == len(old):
                split["transition"] = "same" if len(keys) == len(old) else "append"
        if anchor and meta["profile"] == "C":
            current = set(keys)
            split["previous_digest"] = digest
            split["transition"] = ("same" if current == old.keys() else
                                   "append" if old and old.keys() < current else "unknown")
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
            keys = np.array(split["keys"], dtype="V16")
            extra = {}
            if selected.meta["profile"] == "B":
                seal = sha256(split["sha256"].encode() + keys.tobytes()).hexdigest()
                extra["prefix"] = [str(split["size"]), seal]
            core = dict(anchor=anchor, digest=split["sha256"], new=split["new"], keys=keys, values=values)
            np.savez(split["file"], **core, **extra)
            if extra and split["file"].stat().st_size > _MAX_PROJECTION:
                np.savez(split["file"], **core)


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
        opts: dict = {k: v for k, v in plans.items() if k not in tried}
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
