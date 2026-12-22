"""JSONL prediction adapter. Reads inputs, never labels; no model execution hooks."""
import argparse
import json
import sys

try:
    from .model import Model
    from .data import CW_SCHEMA, decode_signal, flatten, json_value
except ImportError:
    from model import Model
    from data import CW_SCHEMA, decode_signal, flatten, json_value
import numpy as np


def _cwru(model, head, inputs):
    """A fitted spectral classifier never consumes the six starter statistics."""
    if (model.meta["paths"] != CW_SCHEMA or not isinstance(inputs, dict)
            or inputs.keys() != {"cwru_f64le"}):
        raise ValueError("expected CWRU waveform")
    signal = decode_signal(inputs)
    x = signal - signal.mean()
    squared = x*x
    if not squared.sum():
        raise ValueError("constant vibration signal")
    # Same reductions as signals.features, with one centering and one
    # squared waveform per request. Preserve older envelope layouts.
    power = np.abs(np.fft.rfft(x)[1:])**2
    from signals import modulation, mix_orders
    envelope = (modulation(squared) if head.get("layout") == "bounded"
                else (np.abs(np.fft.rfft(squared)[1:129])**2).reshape(32, 4).sum(1))
    bands = np.concatenate((power.reshape(64, 8).sum(1), envelope))
    bands += 1.e-12
    np.log(bands, out=bands)
    if not np.isfinite(bands).all():
        raise ValueError("invalid CWRU spectrum")
    # Keep only immutable checkpoint arrays between requests. The order of
    # reductions and the two separate centering terms match signals.design.
    cached = getattr(model, "_cwru_arrays", None)
    if cached is None or cached[0] is not head:
        cached = model._cwru_arrays = (head, *(np.asarray(head[k], dtype=float)
                                               for k in ("mean", "scale", "weights", "bias")))
    _, mean, scale, weights, bias = cached
    bands[:64] -= bands[:64].mean()
    bands[64:] -= bands[64:].mean()
    logits = ((bands - mean) / scale).reshape(1, -1) @ weights + bias
    if "modes" in head:
        from signals import mode_logits
        extra = getattr(model, "_cwru_modes", None)
        if extra is None or extra[0] is not head:
            extra = model._cwru_modes = (head, np.asarray(head["modes"]["projection"]),
                                         np.asarray(head["modes"]["offset"]))
        logits += mode_logits(bands[None], extra[1], extra[2])
    if "orders" in head:
        params = getattr(model, "_cwru_orders", None)
        if params is None or params[0] is not head:
            params = model._cwru_orders = (head, np.asarray(head["orders"]["projection"]),
                                            np.asarray(head["orders"]["offset"]))
        logits = mix_orders(bands[None], logits, params[1], params[2],
                            head["orders"]["separation"], head["orders"]["order_gap"],
                            head["orders"].get("race"), head["orders"].get("carrier"),
                            head["orders"].get("harmonics"))
        if "burst47" in head["orders"] and logits.argmax() == head["orders"]["race"][2]:
            from signals import burst, mix_burst
            logits = mix_burst(logits, burst(squared[None]), head["orders"])
    p = np.exp(logits - logits.max(1, keepdims=True))
    return (p / p.sum(1, keepdims=True))[0]


def predict(model, inputs):
    head = model.meta.get("signal_v5", {})
    if model.meta.get("profile") == "B" and head.get("transfer") == 9 and "anchor" in head:
        from ims import predict as bearing
        return {"outputs": {"value": bearing(model, inputs)}}
    if model.meta.get("profile") == "C" and "student" in head:
        from distill_v32 import predict as engine
        return {"outputs": {"value": engine(model, inputs)}}
    if model.meta.get("profile") == "A" and head.get("relative_spectrum"):
        output = _cwru(model, head, inputs)
    else:
        paths, values = flatten(inputs, extend="signal_v5" in model.meta)
        if paths != model.meta["paths"]:
            raise ValueError("prediction feature schema differs from checkpoint")
        output = model.predict(np.asarray([values], dtype=np.float64))[0]
    if model.meta["task"] == "regression":
        return {"outputs": {"value": float(output)}}
    return {"outputs": [{"label": label, "score": float(score)} for label, score in zip(model.meta["classes"], output)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    model = Model.load(args.checkpoint)
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json_value(line)
        if not isinstance(request, dict) or set(request) - {"task", "inputs"} or "inputs" not in request:
            raise ValueError("prediction request requires only task and inputs")
        if request.get("task", model.meta["task"]) != model.meta["task"]:
            raise ValueError("prediction task mismatch")
        print(json.dumps(predict(model, request["inputs"]), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
