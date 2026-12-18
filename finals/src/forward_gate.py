"""Stress a fitted update against possible wear before changing the parent."""
import numpy as np

import adaptation
from evidence import TrainingSplit


def forecast(task, head, train):
    if not isinstance(train, TrainingSplit) or not train.get("projected") or not train["new"].any():
        raise ValueError("forward check requires new training projections")
    m = train["new"]
    x, y = train["x"][m], train["y"][m]
    p = adaptation.predict(task, head, x)
    span = float(2*np.subtract(*np.quantile(y, [.75, .25])))
    residual = float(np.median(y-p))
    # RUL can fall while the readout saturates. Shrink a noisy local slope
    # toward the prior that lower-life predictions track wear more closely.
    centered = y-y.mean()
    prior = np.clip(1.-np.median(p)/max(head["max_rul"], 1.), 0., 1.)
    ridge = max(1., span**2)
    slope = float(np.clip((centered @ (p-p.mean())+ridge*prior)/(centered @ centered+ridge), 0., 1.))
    horizon = min(span, max(0., float(np.median(y))))
    advance = horizon*(1-slope)
    lower = residual-horizon*(1-max(0., slope-2/len(y)**.5))
    return dict(n=len(y), stress=lower, residual=residual, span=span, slope=slope,
                forward=residual-advance, over=float(np.mean(p > y)))


def assess(task, parent, child, train, before, after):
    import drift
    head = parent.meta["signal_v5"]
    info = forecast(task, head, train)
    x = train["x"][train["new"]]
    last = child.meta["signal_v5"]
    prediction = adaptation.predict(task, last, x)
    delta = prediction-adaptation.predict(task, head, x)
    move = float(np.median(delta))
    base = bool(drift.accept(task, before, after))
    # Compare identical changes under partial and full residual drift. This
    # is a sensitivity check, never an observation from the next stage.
    gap = info["residual"]-info["forward"]
    costs = [move*(move-2*(info["residual"]-factor*gap)) for factor in (.5, 1.)]
    reliable = info["n"] >= 4 and info["span"] > 0
    conflict = reliable and min(costs) > 0 and abs(move) > .05*info["span"]
    check = "drift_cost" if conflict else None
    if task == "C":
        # Restoring a previous downward correction is different from raising
        # the estimate past the unadapted reference. Stress the latter.
        frozen = adaptation.reference(head, x[:, 0])
        overshoot = float(np.median(prediction-frozen))
        info.update(overshoot=overshoot, level=float(np.median(frozen)))
        if last.get("bank") and last["bank"][-1].get("mode") == "window" and reliable:
            # Identical validation predictions are possible for a genuinely
            # local update. Require training evidence and zero slice changes.
            if (all(before.get(k) == after.get(k) for k in
                    ("rmse", "historic_rmse", "fresh_rmse", "rul_rmse"))
                    and "fresh_rmse" in before and abs(info["residual"]) > .05):
                base = True
        method = last["bank"][-1].get("method") if last.get("bank") else None
        # Unanimous underestimation supports an envelope correction. Direct
        # shifts and blends are more exposed to a reversal at high RUL.
        envelope = method in ("envelope", "window")
        conflict = (reliable and (not envelope or info["over"] > 0)
                    and info["level"] >= .5*head["max_rul"]
                    and move > .05*info["span"] and overshoot > 0
                    and (not head.get("bank") or info["residual"] < 0)
                    and info["stress"] < .5*move)
        check = "upward_reversal" if conflict else None
        # A second full wear adjustment can double count wear when the
        # parent already tracks the falling labels.
        # Above the cross-fitted high-life knee the readout saturates.
        # A short, noisy slope there is not evidence of double-counted wear.
        knee = head.get("transfer_bias", {}).get("knee", head["max_rul"])
        info["knee"] = float(knee)
        if (reliable and info["level"] < knee and info["slope"] > .5
                and move < -.5*info["span"] and min(costs) > 0):
            check = "double_wear"
        # Small corrections with contradictory drift evidence must improve
        # aggregate validation or materially recover the fresh slice.
        if (reliable and after["rmse"] >= before["rmse"] and "fresh_rmse" in before
                and after["fresh_rmse"] >= .9*before["fresh_rmse"]
                and abs(move) < .2*info["span"] and info["residual"]*move < 0
                and (move > 0 or 1/3 <= info["over"] <= 2/3)):
            check = "weak_recovery"
    reason = "validation" if not base else "forward_risk" if check else "pass"
    return dict(info, move=move, cost=costs, validation=base, risk=check, reason=reason, passed=reason=="pass")
