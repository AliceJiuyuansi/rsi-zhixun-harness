"""C decision evidence. Keep the full trace locally, quantize only the model input."""
import numpy as np

import control_v34
import device_state as ds
from evidence import TrainingSplit


def observe(parent, train, metrics):
    if not isinstance(train, TrainingSplit):
        raise ValueError("training split required")
    residual = None
    if train.get("projected"):
        mask = train["new"] & (train["x"][:, 6] > 0.)
        if np.any(mask):
            h = parent.meta["signal_v5"]
            residual = train["y"][mask]-ds.predict(h, train["x"][mask])
    fleet = ds.evidence(parent, train, residual=residual)
    check = control_v34.audit(parent, train)
    state = control_v34.state(parent, train, metrics, fleet, check, residual=residual)
    if train.get("projected") and "scale" in parent.meta["signal_v5"] and residual is not None:
        state["model"] = "scale"
        shift = 1000.*train["x"][mask, 18]
        state["scale"] = control_v34.rounded([shift.mean(), shift.std()])
    if train.get("projected") and residual is not None:
        if "independent" in parent.meta["signal_v5"]:
            state["model"] = "flight"
            v = train["x"][mask, 18:20]
            state["scale"] = control_v34.rounded([v[:, 0].mean(), v[:, 1].mean()])
        gaps = np.diff(np.sort(train["y"][mask]))
        if len(gaps) >= 2:
            state["cadence"] = control_v34.rounded([gaps.mean(), gaps.std()/max(1., gaps.mean())])
    import clock_v38
    clock_v38.evidence(parent, train, state)
    return fleet, state, check


def quant(values, factor=10):
    return [round(x*factor) for x in values]


def drift_flag(control, fresh):
    """Evidence of a directional error on the unabsorbed training release."""
    mean, mad, _ = control["error"]
    if fresh < 3 or control["bias"] == "mixed" or abs(mean) <= max(1., mad):
        return "uncertain"
    return "persistent" if fresh >= 8 else "clear"


def compact(obs, named, choices):
    """Fixed order and precision, identical for counterfactual replay and SDK."""
    c = obs["control"]
    body = dict(task="C", signal=obs["signal"], choices=choices)
    if obs["signal"] == "init":
        body["fleet"] = quant(c["fleet"]+[c["span_skew"], *c["gas"], c["parent"]], 100)
        if "lag" in c and "clock" in choices:
            body["lag"] = quant(c["lag"], 100)
    elif "speed" in c:
        # First-release action and quality evidence. Only rows available
        # before this decision enter the compact sampler observation.
        a = c["state"]
        body.update(regime=c["regime38"], model=c["model"],
                    speed=quant(c["speed"], 100), err=quant(c["error"]),
                    wear=quant([a[k] for k in (0, 3, 6, 7, 11, 12)]),
                    type=quant([a[4], a[5], c["gas"][2], c["gas"][3]]),
                    cold=quant(c.get("cold_rmse", [])+c.get("cold_bias", [])),
                    uncertainty="high" if c["speed"][1] < .1 else "low")
    elif len(c["state"]) >= 15:
        a = c["state"]
        # Time support, phase, standardized wear and its change, thermal conflict.
        regime = "faint" if a[6] <= 6. else "terminal" if a[12] < .35 else "visible"
        body.update(regime=regime, model=c["model"], prior=c["prior"], bias=c["bias"],
                    wear=quant([a[0], a[1], a[3], a[6], a[7], a[11], a[12], a[14]]),
                    err=quant([a[2], a[10], *c["error"], a[13]]),
                    gas=quant(c["gas"]+[a[4], a[5], a[8], a[9]]),
                    val=quant(c["check"]))
        if "arrival" not in choices and not obs.get("failed"):
            body["drift"] = drift_flag(c, a[0])
            if c["prior"] == "arrival" and "cadence" in c:
                body["gaps"] = quant(c["cadence"])
        if "arrival" in choices and "cadence" in c:
            body["first_gap"] = "irregular" if c["cadence"][1] > .1 else "regular"
            body["gaps"] = quant(c["cadence"])
        if "cold_rmse" in c:
            body["cold"] = quant(c["cold_rmse"]+c["cold_bias"]+c.get("scale", []))
        if "shift" in c:
            body["shift"] = quant(c["shift"])
    else:
        body["state"] = c["state"]
    if obs.get("failed"):
        body["retry"] = [named.get(k, k) for k in obs["failed"]]
        for key in ("rejected_delta", "reject"):
            if key in obs:
                body[key] = obs[key]
    body["reply"] = "只输出候选名"
    return body
