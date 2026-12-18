"""Single-waveform IMS inference with the same readout as batched drift.predict."""
import math
import numpy as np
from baselines.data import decode_signal, _signal_schema

_SCHEMA = list(_signal_schema(("crest", "diff_rms", "kurtosis", "mean_abs", "peak_to_peak",
                               "rms", "rms_recent", "rms_relative")))


def predict(model, inputs):
    # Only fitted IMS heads enter this path. Initial CPU models need all features.
    if model.meta["paths"] != _SCHEMA or not isinstance(inputs, dict):
        raise ValueError("incompatible IMS input")
    x = decode_signal(inputs)
    if x.shape != (20480,):
        raise ValueError("invalid IMS waveform")
    recent, relative = inputs["rms_recent"], inputs["rms_relative"]
    for value in (recent, relative):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("invalid IMS summary")
    head = model.meta["signal_v5"]
    arrays = getattr(model, "_ims_arrays", None)
    if arrays is None or arrays[0] != head["anchor"]:
        arrays = model._ims_arrays = (head["anchor"], *(np.asarray(head[k], dtype=float)
                                                      for k in ("mean", "scale", "weights")))
    _, mean, scale, weights = arrays
    x -= x.sum()/len(x)
    rms = math.sqrt(np.square(x).sum()/len(x))
    if rms == 0.:
        raise ValueError("constant vibration signal")
    # Keep the exact same 128 bands, discarding the DC component.
    bins = np.fft.rfft(x)[1:]
    # Reuse the disposable FFT buffer for the two squared components.
    np.square(bins.view(np.float64), out=bins.view(np.float64))
    energy = (bins.real + bins.imag).reshape(128, -1).sum(1)
    out = float(((np.log(energy + 1.e-12)-mean)/scale) @ weights)+head["bias"]
    x /= rms
    crest = round(float(np.abs(x).max()), 9)
    np.square(x, out=x)
    np.square(x, out=x)
    kurtosis = round(float(x.sum())/len(x), 9)
    rms = round(rms, 9)
    a, b, c = head["threshold"]
    severity = max(recent*relative/max(rms, 1.e-9)/a, kurtosis/b, crest/c)
    life = head["max_rul"]
    out = min(life, max(0., out))
    out += head["spec"]["cap"]*min(1., max(0., (severity-1)*3))*min(0., head["tail"]-out)
    p = min(life, max(0., out-head.get("forward_half", 0.)))
    signature = math.log(max(rms, 1.e-9)/max(relative, 1.e-9))
    delta = 0.
    for local in head.get("bank", []):
        shift = local["offset"]
        if "mix" in local:
            shift += local["mix"]*(local["target"]-p-shift)
        d = (signature-local["center"])/local["width"]
        r = (p-local["level"])/max(local["radius"], 1.e-9)
        k = math.exp(-.5*(d*d+r*r))
        delta = .5*(1.-k)*delta + k*shift
    return min(life, max(0., p+delta))
