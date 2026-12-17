"""Only configurations are enumerated. No fitting or future observations here."""

import math
import residual as r

Z = [1, 0, 0, 1, 0, 0]


def fixed(model, stalls):
    return r.decode(r.baseline(model, stalls), Z, 0.25)


def steps(model, n, s):
    return math.ceil((n + round(n * s["balance"])) / model.meta["batch_size"]) * s["epochs"] if s else 0


def menu(model, n, stalls, max_steps=None):
    base = fixed(model, stalls)
    task = model.meta["profile"]
    choices = [
        base,
        dict(base, lr=base["lr"] * 0.7),
        dict(base, lr=base["lr"] * 1.3),
        dict(base, epochs=base["epochs"] + 1),
        dict(base, epochs=base["epochs"] - 1),
        dict(base, dropout=base["dropout"] * 1.5, weight_decay=base["weight_decay"] * 1.5),
        dict(base, dropout=base["dropout"] * 0.7, weight_decay=base["weight_decay"] * 0.7),
        dict(base, balance={"A": 0.65, "B": 0.0, "C": 0.45}[task]),
        None,
    ]
    out = {}
    for i, s in enumerate(choices):
        if s is not None:
            if not (
                1 <= s["epochs"] <= 8
                and 0.0001 <= s["lr"] <= 0.01
                and 0 <= s["balance"] <= 1
                and 0 <= s["weight_decay"] <= 0.01
                and 0 <= s["dropout"] <= 0.3
                and 0.1 <= s["clip"] <= 10
                and 0.1 <= s["hidden_lr"] <= 2
                and 1 <= s["patience"] <= 5
            ):
                continue
            if max_steps is not None and steps(model, n, s) > max_steps:
                continue
        if s not in out.values():
            out["A" + str(i)] = s
    return out
