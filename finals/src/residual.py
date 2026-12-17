"""Shared online/offline controller. Only verified training rows may enter fit or a probe."""

import math
import time
from copy import deepcopy
import numpy as np
from evidence import TrainingSplit, score

ZERO = [0] * 6
# log2 LR, epochs, log2 decay, dropout, sampling, log2 clip, hidden LR factor, patience
B = np.array(
    [
        [0.5, 0, 0, 0, -0.25, 0],
        [0, 2, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
        [0, 0, 0.05, 0, 0, 0],
        [0, 0, 0, 0.2, 0, 0],
        [0, 0, 0, 0, -0.5, 0],
        [0, 0, 0, 0, 0, 0.3],
        [0, 1, 0, 0, 0, 0],
    ],
    dtype=float,
)


def valid(z):
    return (
        type(z) is list
        and len(z) == 6
        and all(type(x) is int and -2 <= x <= 2 for x in z)
        and sum(x != 0 for x in z) <= 2
    )


def decode(base, z, strength):
    if not valid(z) or not any(z) or not 0 < strength <= 1:
        return base.copy()
    step, depth, wd, drop, balance, clip, adapt, patience = (strength * (B @ z)).tolist()

    def change(x):
        return int(math.copysign(math.floor(abs(x) + 0.5), x))

    def bound(x, lo, hi):
        return min(hi, max(lo, x))

    return dict(
        lr=bound(base["lr"] * 2**step, 0.0001, 0.01),
        epochs=bound(base["epochs"] + change(depth), 1, 8),
        weight_decay=bound(base["weight_decay"] * 2**wd, 0.0, 0.01),
        dropout=bound(base["dropout"] + drop, 0.0, 0.3),
        balance=bound(base["balance"] + balance, 0.0, 1.0),
        clip=bound(base["clip"] * 2**clip, 0.1, 10.0),
        hidden_lr=bound(base["hidden_lr"] + adapt, 0.1, 2.0),
        patience=bound(base["patience"] + change(patience), 1, 5),
    )


def strength(z, history):
    """Only measured paired gains count. Do not treat repeats of a parent as independent."""
    if not valid(z) or not any(z):
        return 0.0
    seen = {}
    for row in history:
        gain = row.get("gain_vs_baseline")
        if row.get("z") == z and type(gain) in (int, float) and row.get("parent"):
            seen[row["parent"]] = gain
    if not seen:
        return 0.25
    gains = np.asarray(list(seen.values()))
    if gains.mean() <= 0:
        return 0.0
    if len(gains) < 2 or gains.mean() <= gains.std(ddof=1) / math.sqrt(len(gains)):
        return 0.25
    return 1.0 if len(gains) >= 3 and gains.min() > 0 else 0.5


def metric(model):
    return "macro_f1" if model.meta["task"] == "classification" else "rmse"


def gain(key, new, old):
    return new - old if key == "macro_f1" else (old - new) / max(old, 1e-9)


def baseline(model, stalls):
    # Absolute anchors prevent residuals from compounding across rounds.
    task = model.meta["profile"]
    return dict(
        lr=0.003 * (0.5 if stalls else 1.0),
        epochs=2 if stalls else 4,
        weight_decay=0.0001,
        dropout=0.025,
        balance=0.25 if task == "A" else 0.1,
        clip=5.0,
        hidden_lr=1.0,
        patience=2,
    )


def probe(model, data):
    if not isinstance(data, TrainingSplit):
        raise ValueError("training probe only")
    idx = np.linspace(0, len(data["y"]) - 1, min(len(data["y"]), 128), dtype=int)
    x, y = model.normalized(data["x"][idx]), data["y"][idx]
    h, logits = model.forward(x)
    if metric(model) == "macro_f1":
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        loss = -np.log(np.maximum(p[np.arange(len(y)), y], 1e-300)).mean()
        p[np.arange(len(y)), y] -= 1
        delta = p
    else:
        err = logits[:, 0] - (y - model.meta["target_mean"]) / model.meta["target_scale"]
        loss, delta = np.mean(err**2), 2 * err[:, None]
    gradient = x.T @ ((delta @ model.params["w2"].T) * (1 - h**2)) / len(y)
    return gradient, float(loss)


def gradient_info(g):
    energy = np.linalg.svd(g, compute_uv=False) ** 2
    return dict(
        norm=float(np.linalg.norm(g)),
        **{
            "top%d_energy" % k: float(energy[:k].sum() / energy.sum()) if energy.sum() else None
            for k in (1, 4, 8)
            if k < len(energy)
        },
    )


def drift(train, val):
    x, v = train["x"], val["x"]
    psi = []
    for a, b in zip(x.T, v.T):
        cuts = np.unique(np.quantile(a, np.arange(1, 10) / 10))

        def freq(col):
            n = np.bincount(np.searchsorted(cuts, col), minlength=len(cuts) + 1) + 0.5
            return n / n.sum()

        p, q = freq(a), freq(b)
        psi.append(float(((p - q) * np.log(p / q)).sum()))
    return dict(
        psi_mean=float(np.mean(psi)),
        psi_max=max(psi),
        share_above_02=float(np.mean(np.array(psi) > 0.2)),
        top_columns=[int(i) for i in np.argsort(psi)[::-1][:3]],
        train_n=len(x),
        val_n=len(v),
    )


def errors(model, data, train):
    y = data["y"]
    pred = model.predict(data["x"])
    if metric(model) == "macro_f1":
        names = model.meta["classes"]
        c = np.zeros((len(names), len(names)), dtype=int)
        np.add.at(c, (y, pred.argmax(axis=1)), 1)
        f = 2 * np.diag(c) / np.maximum(1, c.sum(0) + c.sum(1))
        np.fill_diagonal(c, 0)
        a, b = np.unravel_index(c.argmax(), c.shape)
        return dict(
            class_f1=dict(zip(names, f.tolist())),
            confusion=[names[a], names[b], int(c[a, b])] if c.max() else None,
            train_counts=np.bincount(train["y"], minlength=len(names)).tolist(),
        )
    e = pred - y

    def slices(col, ref):
        group = np.searchsorted(np.quantile(ref, [1 / 3, 2 / 3]), col)
        return [float(np.sqrt(np.mean(e[group == i] ** 2))) if np.any(group == i) else None for i in range(3)]

    info = dict(
        rul_low_mid_high_rmse=slices(y, train["y"]),
        over_ratio=float(np.mean(e > 0)),
        abs_error_p95=float(np.quantile(abs(e), 0.95)),
    )
    if model.meta["profile"] == "C":
        idx = next((i for i, p in enumerate(train["paths"]) if '"condition_00"' in p), None)
        if idx is not None:
            info["condition_00_rmse"] = slices(data["x"][:, idx], train["x"][:, idx])
    return info


def observe(model, train, val, history, index, total=10, seconds=None):
    key = metric(model)
    tr, va = score(model, train)[key], score(model, val)
    g, loss = probe(model, train)
    stalls = 0
    for row in reversed(history):
        if row.get("selected") in ("R", "B"):
            break
        stalls += 1
    last = history[-1] if history else {}
    dist = drift(train, val)
    grad = gradient_info(g)
    grad.update(last.get("updates", {}))
    gap = tr - va[key] if key == "macro_f1" else (va[key] - tr) / max(tr, 1e-9)
    return dict(
        task=model.meta["profile"],
        metric=key,
        round=index,
        rounds_left=max(0, total - index),
        budget=dict(seconds_left=seconds, max_epochs_per_branch=8, total_epochs=16),
        baseline=baseline(model, stalls),
        stagnation=stalls,
        performance=dict(train=tr, val=va, gap=gap, train_probe_loss=loss),
        dynamics=last.get("dynamics"),
        gradient=grad,
        distribution=dist,
        error_structure=errors(model, val, train),
        history=[
            {
                k: row.get(k)
                for k in (
                    "round",
                    "z",
                    "strength",
                    "gain_vs_parent",
                    "gain_vs_baseline",
                    "accepted",
                    "selected",
                    "cost_seconds",
                    "outcome",
                )
            }
            for row in history[-3:]
        ],
    )


def sample_rows(model, data, power):
    y = data["y"]
    if metric(model) == "macro_f1":
        counts = np.bincount(y)
        weights = counts.max() / counts[y]
    else:
        weights = 1.0 + (y <= np.quantile(y, 0.33)).astype(float) + (model.predict(data["x"]) > y)
    # Deterministic extra draws; keep every training example.
    prob = np.cumsum(weights) / weights.sum()
    n = round(len(y) * power)
    extra = np.searchsorted(prob, (np.arange(n) + 0.5) / max(n, 1))
    return np.concatenate((np.arange(len(y)), extra))


def trial(parent, train, val, spec, stop=lambda: False, quota=None):
    if not isinstance(train, TrainingSplit) or train["paths"] != parent.meta["paths"]:
        raise ValueError("training split or schema")
    if not (1 <= spec["epochs"] <= 8 and 0.0001 <= spec["lr"] <= 0.01 and 0 <= spec["balance"] <= 1):
        raise ValueError("unsafe configuration")
    if stop():
        raise TimeoutError("deadline")
    start = time.monotonic()
    child = deepcopy(parent)
    child.meta["learning_rate"] = spec["lr"]
    rows = sample_rows(parent, train, spec["balance"])
    enhanced = parent.meta.get("profile") == "A" and "pair_mix" in spec
    if enhanced:
        import task_a
        head, pair_info = task_a.prepare(parent, child, train, rows, spec, stop)
        readouts = []
    x, y = train["x"][rows], train["y"][rows]
    key = metric(parent)
    best, peak, losses, vals = None, 0, [], []
    controls = {k: spec[k] for k in ("weight_decay", "dropout", "clip", "hidden_lr")}
    if quota is not None:
        if quota<=0:raise ValueError('quota')
        per_epoch=math.ceil(len(y)/child.meta["batch_size"])
        max_epochs=math.ceil(quota/per_epoch)
    else:max_epochs=spec["epochs"]
    for i in range(1, max_epochs + 1):
        if quota is not None:controls['max_batches']=quota-(i-1)*per_epoch
        (loss,) = child.fit(x, y, 1, stop=stop, **controls)
        if not math.isfinite(loss):
            raise ValueError("nonfinite loss")
        losses.append(loss)
        if enhanced:
            value, readout = task_a.evaluate(child, val, head, spec)
            readouts.append(readout)
        else:
            value = score(child, val)[key]
        vals.append(value)
        if best is None or gain(key, value, vals[peak - 1]) > 0:
            best, peak = deepcopy(child), i
        if quota is None and i - peak >= spec["patience"]:
            break
    g0, _ = probe(parent, train)
    g1, _ = probe(best, train)
    w = parent.params["w1"]
    updates = dict(
        cosine=float(np.sum(g0 * g1) / max(1e-12, np.linalg.norm(g0) * np.linalg.norm(g1))),
        norm_ratio=float(np.linalg.norm(g1) / max(1e-12, np.linalg.norm(g0))),
        update_ratio=float(np.linalg.norm(best.params["w1"] - w) / max(1e-12, np.linalg.norm(w))),
    )
    dynamics = dict(
        loss=losses,
        validation=vals,
        best_epoch=peak,
        epochs_since_best=len(vals) - peak,
        loss_slope=(losses[-1] - losses[0]) / max(1, len(losses) - 1),
        validation_trend="off_peak" if vals[-1] != vals[peak - 1] else "at_peak",
    )
    extra = {}
    if enhanced:
        extra["ball_outer"] = dict(pair_info, epochs=readouts, selected=readouts[peak-1])
    return best, dict(
        **extra,
        spec=spec,
        value=vals[peak - 1],
        steps=child.meta["steps"] - parent.meta["steps"],
        cost_seconds=time.monotonic() - start,
        updates=updates,
        dynamics=dynamics,
    )
