"""Task A only. Train a small conditional head without changing the parent input schema."""
import json
import numpy as np
from evidence import TrainingSplit, score

HEAD = "ball_outer_v3"
FIELDS = ("diff_rms", "rms", "mean_abs", "peak_to_peak", "crest")
PAIR = ("Ball", "Outer")


def configure(model, train, opts, obs):
    """Describe only executable actions and preserve v2 fallback on other schemas."""
    if model.meta.get("profile") != "A" or model.meta["task"] != "classification":
        return opts, obs
    try:
        schema(model.meta)
    except (ValueError, KeyError, TypeError):
        return opts, obs
    if any(np.count_nonzero(train["y"] == model.meta["classes"].index(k)) < 8 for k in PAIR):
        return opts, obs
    # Keep the old meanings of A0 (fixed residual) and A2 (higher learning rate).
    # A7 redirects some of the existing extra draws instead of increasing batch counts.
    base = opts["A0"]
    plans = {"A0": dict(base, pair_mix=0.65, hard_fraction=0.0)}
    if obs["stall"]:
        plans["A1"] = dict(opts["A1"], pair_mix=0.9, hard_fraction=0.0)
        plans["A8"] = None
    else:
        plans["A2"] = dict(opts["A2"], pair_mix=0.9, hard_fraction=0.0)
    plans["A7"] = dict(base, pair_mix=0.9, hard_fraction=0.5)
    menu = {}
    for name, plan in plans.items():
        source = "A0" if name == "A7" else name
        menu[name] = dict(steps=obs["choices"][source]["steps"],
                          change={k: v for k, v in (plan or {}).items() if base.get(k) != v})
    return plans, dict(obs, choices=menu, policy="lora_ver3",
        pair_rule="Ball/Outer专用分类器仅在验证改善时融合。pair_mix为融合上限，hard_fraction为追加样本中两类难例占比。A7不增加总步数。A8跳训。",
        pair_current=model.meta.get(HEAD, {}).get("mix", 0.0),
        pair_f1={k: obs["error"]["class_f1"][k] for k in PAIR})


def schema(meta):
    # Match baselines.data.flatten's JSON-encoded path, never depend on column order.
    paths = [json.loads(p) for p in meta["paths"]]
    return ([paths.index([["key", k]]) for k in FIELDS],
            [meta["classes"].index(k) for k in PAIR])


def features(x, columns):
    d, rms, mean_abs, peak, crest = np.abs(x[:, columns]).T
    def log_safe(a):
        return np.log(np.maximum(a, 1e-12))
    # Log ratios are stable across vibration amplitudes and avoid dividing by near zero.
    energy = log_safe(rms)
    shape = energy - log_safe(mean_abs)
    return np.column_stack((log_safe(d) - energy, shape, log_safe(peak) - energy,
                            log_safe(crest) + shape))


def design(raw, centre, scale):
    z = np.clip((raw - centre) / scale, -6.0, 6.0)
    # Prefer the relative first-difference feature; shrink the other three more.
    z[:, 1:] *= 0.45
    return np.column_stack((np.ones(len(z)), z))


def fit_head(model, train, stop):
    if not isinstance(train, TrainingSplit) or model.meta.get("profile") != "A":
        raise ValueError("A training split required")
    cols, (ball, outer) = schema(model.meta)
    y = train["y"]
    use = (y == ball) | (y == outer)
    target = (y[use] == ball).astype(float)
    raw = features(train["x"][use], cols)
    centre, scale = raw.mean(0), np.maximum(raw.std(0), 1e-6)
    x = design(raw, centre, scale)
    counts = np.bincount(target.astype(int), minlength=2)
    weight = len(target) / (2.0 * counts[target.astype(int)])
    beta = np.zeros(x.shape[1])
    penalty = np.diag([1e-6, 1.0, 1.0, 1.0, 1.0])
    # Small, deterministic regularized logistic fit. No validation rows in this solver.
    for iteration in range(1, 9):
        if stop():
            raise TimeoutError("pair head deadline")
        prob = 1.0 / (1.0 + np.exp(-np.clip(x @ beta, -30, 30)))
        grad = x.T @ (weight * (prob - target)) + penalty @ beta
        hessian = x.T @ ((weight * prob * (1 - prob))[:, None] * x) + penalty
        step = np.linalg.solve(hessian, grad)
        beta -= step
        if np.max(np.abs(step)) < 1e-6:
            break
    if not np.isfinite(beta).all():
        raise ValueError("nonfinite specialist")
    return dict(centre=centre.tolist(), scale=scale.tolist(), beta=beta.tolist(),
                train_sha256=train["sha256"], mix=0.0, iterations=iteration)


def fuse(meta, x, p):
    head = meta[HEAD]
    cols, (ball, outer) = schema(meta)
    z = design(features(x, cols), np.asarray(head["centre"]), np.asarray(head["scale"]))
    prob = 1.0 / (1.0 + np.exp(-np.clip(z @ np.asarray(head["beta"]), -30, 30)))
    top = p.argmax(axis=1)
    use = (top == ball) | (top == outer)
    mix = head["mix"]
    mass = p[use, ball] + p[use, outer]
    p[use, ball] = (1 - mix) * p[use, ball] + mix * mass * prob[use]
    p[use, outer] = np.maximum(0.0, mass - p[use, ball])
    return p


def prepare(parent, child, train, rows, spec, stop):
    """Fit once per training snapshot; keep the parent and its Adam tensors untouched."""
    old = child.meta.pop(HEAD, None)
    if old and old.get("train_sha256") == train["sha256"]:
        head = old
        newton = 0
    else:
        try:
            head = fit_head(child, train, stop)
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            return None, dict(status="disabled", solver_steps=0, hard_rows=0)
        newton = head["iterations"]
    n = round((len(rows) - len(train["y"])) * spec["hard_fraction"])
    if n:
        y = train["y"]
        _, (b, o) = schema(parent.meta)
        pair = np.flatnonzero((y == b) | (y == o))
        p = parent.predict(train["x"][pair])
        truth = y[pair]
        rival = np.where(truth == b, o, b)
        margin = p[np.arange(len(pair)), truth] - p[np.arange(len(pair)), rival]
        # Bounded deterministic draws favor low-margin examples without dropping any original.
        weight = 0.2 + np.square(1 - margin)
        cumulative = np.cumsum(weight)
        positions = (np.arange(n) + 0.5) * cumulative[-1] / n
        rows[-n:] = pair[np.searchsorted(cumulative, positions)]
    return head, dict(status="available", solver_steps=newton, hard_rows=n)


def evaluate(child, val, head, spec):
    """Compare two readouts of the same fitted weights. No second MLP is trained."""
    child.meta.pop(HEAD, None)
    plain = score(child, val)["macro_f1"]
    if head is None:
        return plain, dict(plain=plain, fused=None, selected_mix=0.0)
    child.meta[HEAD] = dict(head, mix=spec["pair_mix"])
    fused = score(child, val)["macro_f1"]
    if fused <= plain:
        child.meta.pop(HEAD)
    return max(plain, fused), dict(plain=plain, fused=fused,
        selected_mix=child.meta.get(HEAD, {}).get("mix", 0.0))
