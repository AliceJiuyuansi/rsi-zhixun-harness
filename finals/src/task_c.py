"""C-only policy. Separate same-split scores from cross-stage action outcomes."""
from copy import deepcopy
import math
import numpy as np

import evidence
import residual


def configure(model, train, opts, obs, recent, parent_hash):
    if model.meta["profile"] != "C" or obs["task"] != "C":
        raise ValueError("C policy used for another task")
    # A held parent keeps its identity across projections. Do not compare raw
    # RMSE across them, or blacklist actions on a different set of weights.
    rows = [e for e in recent if e.get("outcome") in ("adopt", "hold")
            and type(e.get("steps")) is int and e["steps"] > 0
            and type(e.get("gain_vs_parent")) in (float, int)
            and math.isfinite(e["gain_vs_parent"])]
    failed = []
    for row in reversed(rows):
        if row["accepted"] or row["parent"] != parent_hash:
            break
        failed.append(row["choice"])
    recent_actions = [
        dict(action=e["choice"], gain=round(e["gain_vs_parent"], 5),
             adopted=e["accepted"], bias_sign=int(np.sign(e["bias"])) if
             type(e.get("bias")) in (float, int) and math.isfinite(e["bias"]) else None)
        for e in rows[-3:]
    ]
    bias = obs["error"]["bias"]
    direction = 1 if bias >= 0 else -1
    specs = {
        "P8": dict(mode="plain", lr=0.003, epochs=8, batch=64),
        "L1": dict(mode="plain", lr=0.00075, epochs=3, batch=64),
        "D1": dict(mode="correct", lr=0.001, epochs=3, batch=64,
                   direction=direction, extra=0.2),
    }
    # Limit each prompt to three choices. After a rejection, rotate to a
    # distinct training method rather than simply repeating a smaller A0.
    if not failed:
        order = ["P8", "A7", "A0"]
    else:
        biased = abs(bias) >= max(0.25, 0.1 * obs["val"])
        order = ["P8", "D1", "L1"] if biased else ["P8", "L1", "D1"]
        order = [k for k in order if k not in failed[:2]]
        if len(failed) >= 2:
            order = order[:2] + ["A8"]
    opts = dict(opts, **specs)
    choices = {}
    for key in order:
        if key == "A8":
            choices[key] = dict(steps=0)
        elif key in specs:
            spec = specs[key]
            n = len(train["y"])
            upper = n + round(n * spec.get("extra", 0))
            choices[key] = dict(steps=math.ceil(upper / spec["batch"]) * spec["epochs"], **spec)
        else:
            choices[key] = obs["choices"][key]
    policy = dict(default=order[0], parent_rejections=len(failed), recent=recent_actions)
    return opts, dict(obs, choices=choices, c_policy=policy)


def trial(parent, train, val, spec, stop):
    if not isinstance(train, evidence.TrainingSplit) or train["paths"] != parent.meta["paths"]:
        raise ValueError("verified training split required")
    if parent.meta["profile"] != "C":
        raise ValueError("C trial used for another task")
    if "mode" not in spec:
        return residual.trial(parent, train, val, spec, stop)
    if stop():
        raise TimeoutError("time reserve")
    child = deepcopy(parent)
    child.meta.update(learning_rate=spec["lr"], batch_size=spec["batch"])
    x, y = train["x"], train["y"]
    extra = []
    if spec["mode"] == "correct":
        # Only train residuals determine which rows are repeated. The observed
        # validation bias selects a direction, never a label or weight update.
        error = (parent.predict(x) - y) * spec["direction"]
        ranked = np.argsort(-error, kind="stable")
        extra = ranked[error[ranked] > 0][:round(len(y) * spec["extra"])]
        if len(extra):
            x = np.concatenate((x, x[extra]))
            y = np.concatenate((y, y[extra]))
    elif spec["mode"] != "plain":
        raise ValueError("invalid C method")
    # Exactly the baseline plain update, including its last-epoch checkpoint.
    losses = child.fit(x, y, spec["epochs"], stop=stop)
    value = evidence.score(child, val)["rmse"]
    return child, dict(spec=spec, steps=child.meta["steps"] - parent.meta["steps"],
                       value=value, train_extra=len(extra), final_loss=float(losses[-1]))
