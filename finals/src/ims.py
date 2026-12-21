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
    rms = math.sqrt(np.einsum("i,i->", x, x)/len(x))
    if rms == 0.:
        raise ValueError("constant vibration signal")
    # Keep the exact same 128 bands, discarding the DC component.
    bins = np.fft.rfft(x)[1:]
    # Reduce real and imaginary parts in one pass, without band temporaries.
    bands = bins.view(np.float64).reshape(128, -1)
    energy = np.einsum("ij,ij->i", bands, bands)
    spectrum = np.log(energy + 1.e-12)
    out = float(((spectrum-mean)/scale) @ weights)+head["bias"]
    life = head["max_rul"]
    out = min(life, max(0., out))
    # The status correction can only lower an estimate above the tail.
    # Skip unused waveform passes when that correction is identically zero.
    rounded = max(round(rms, 9), 1.e-9)
    if out > head["tail"]:
        a, b, c = head["threshold"]
        severity = recent*relative/rounded/a
        # Use the actual saturation test (4/3 is not exact in binary).
        if (severity-1)*3 < 1.:
            x /= rms
            crest = round(float(np.abs(x).max()), 9)
            np.square(x, out=x)
            kurtosis = round(float(np.einsum("i,i->", x, x))/len(x), 9)
            severity = max(severity, kurtosis/b, crest/c)
        out += head["spec"]["cap"]*min(1., max(0., (severity-1)*3))*(head["tail"]-out)
    p = min(life, max(0., out-head.get("forward_half", 0.)))
    signature = math.log(rounded/max(relative, 1.e-9))
    if "clock_b" in head:
        from bearing_v31 import single
        level = math.log(max(1.e-9, recent*relative/rounded))
        return single(model, head, p, signature, level, spectrum)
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
