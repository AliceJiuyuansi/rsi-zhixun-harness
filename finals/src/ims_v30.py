"""Tiled exact vibration features for IMS and CWRU public splits."""
import hashlib
import math

import numpy as np

from baselines.data import CW_SCHEMA, decode_signal, json_value, sha256
from ims import _SCHEMA as SCHEMA

_TILE = 8
_IMS = (b'"inputs":{"ims_i16le_planes":"', "ims_i16le_planes")
_CWRU = (b'"inputs":{"cwru_f64le":"', "cwru_f64le")


def features(x, out, work):
    """Consume a private float64 tile and reuse one scratch tile across reductions."""
    n = x.shape[1]
    x -= x.sum(1, keepdims=True)/n
    # Discard DC only. Keep magnitude then square: summing real and imaginary
    # powers separately would change the low bits of the log-band features.
    power = work[:, :n//2]
    np.abs(np.fft.rfft(x, axis=1)[:, 1:], out=power)
    np.square(power, out=power)
    if n == 1024:
        # CWRU has 64 log-power and 32 resolved modulations. Preserve
        # NumPy's contiguous per-band summation order from signals.features.
        squared = x*x
        if out.shape[1] > 102:
            from signals import burst
            out[:, 6:-96] = burst(squared)
        out[:, -96:-32] = np.log(power.reshape(len(x), 64, -1).sum(2) + 1e-12)
        from signals import modulation
        envelope = modulation(squared)
        out[:, -32:] = np.log(envelope + 1e-12)
    else:
        out[:, 8:] = np.log(power.reshape(len(x), 128, -1).sum(2) + 1e-12)
    rms = np.sqrt(np.square(x, out=work).sum(1)/n)
    if not rms.all():
        raise ValueError("constant vibration signal")
    diff = np.subtract(x[:, 1:], x[:, :-1], out=work[:, :-1])
    delta = np.sqrt(np.square(diff, out=diff).sum(1)/(n-1))
    low, high = x.min(1), x.max(1)
    crest = np.maximum(high, -low)/rms
    avg = np.abs(x, out=work).sum(1)/n
    x /= rms[:, None]
    np.square(x, out=x)
    kurt = np.square(x, out=x).sum(1)/n
    # np.round can differ by one ulp at decimal ties. Keep the original Python rounding.
    for i, row in enumerate(zip(crest, delta, kurt, avg, high-low, rms)):
        out[i, :6] = [round(float(v), 9) for v in row]


def _prefix(raw, old, digest):
    """Reuse keys in drift._lookup insertion order only after verifying the complete prefix."""
    if old and digest:
        end = 0
        for _ in old:
            end = raw.find(b"\n", end) + 1
            if not end:
                break
        if end:
            h = hashlib.sha256(memoryview(raw)[:end])
            if "sha256:" + h.hexdigest() == digest:
                h.update(memoryview(raw)[end:])
                return tuple(old), "sha256:" + h.hexdigest()
    # Replacement, truncation, reordering or noncanonical rows take the per-line path.
    return (), sha256(raw)


def _parse(raw, start, end, hit, payload=_IMS):
    # The SDK's compact JSON has a large base64 string directly under inputs.
    # Never bypass JSON validation for escaped strings or other layouts.
    marker, field = payload
    loc = raw.find(marker, start, min(start + 512, end))
    if loc >= 0 and raw[start:start+1] == b"{" and raw.find(b"{", start+1, loc) < 0:
        pos = loc + len(marker)
        close = raw.find(b'"', pos, end)
        if close > pos and raw.find(b"\\", pos, close) < 0:
            row = json_value(raw[start:pos] + raw[close:end])
            if not hit:
                # decode_signal validates the entire original payload as strict base64.
                row["inputs"][field] = memoryview(raw)[pos:close]
            return row
    return json_value(raw[start:end])


def read(raw, projection, *, classes=None):
    """Reuse projections, never targets. Training and validation have independent lookups."""
    model, old = projection["model"], projection["lookup"]
    prior, digest = _prefix(raw, old, projection.get("digest"))
    # A standalone full read has no row cache. The file digest remains mandatory.
    full = projection.get("full") and model is None and not old
    cwru = classes is not None
    if cwru and not full:
        raise ValueError("CWRU tiles require an independent full read")
    payload = _CWRU if cwru else _IMS
    if model is None and old:
        raise ValueError("cached projections need their matching B model")
    ids, targets, keys, seen = [], [], [], set()
    missing = []
    rows = []
    start = 0
    view = memoryview(raw)
    while start < len(raw):
        end = raw.find(b"\n", start)
        if end < 0:
            end = len(raw)
        left, start = start, end + 1
        if left == end or (raw[left:left+1].isspace() and not raw[left:end].strip()):
            continue
        if full:
            key = None
        elif len(keys) < len(prior):
            key = prior[len(keys)]
        else:
            if raw[end-1:end] == b"\r":
                end -= 1
            key = hashlib.sha256(view[left:end]).digest()[:16]
        hit = key in old
        row = _parse(raw, left, end, hit, payload)
        if not isinstance(row, dict) or not {"id", "inputs", "answer"} <= row.keys():
            raise ValueError("id, inputs and answer are required")
        name, target = row["id"], row["answer"]
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError("sample IDs must be nonempty and unique")
        if cwru:
            if not isinstance(target, str) or target not in classes:
                raise ValueError("label is outside the configured class list")
            target = classes.index(target)
        elif type(target) not in (float, int) or not math.isfinite(target) or target < 0:
            raise ValueError("RUL must be a finite nonnegative number")
        if not hit:
            missing.append(len(ids))
            rows.append(row["inputs"])
        ids.append(name)
        seen.add(name)
        targets.append(target)
        keys.append(key)
    if not ids:
        raise ValueError("dataset is empty")
    block, length, width = (32, 1024, 102) if cwru else (_TILE, 20480, 136)
    if cwru and projection.get("burst"):
        from signals import BURST
        width += BURST
    matrix = np.empty((len(rows), width))
    wave = np.empty((min(block, len(rows)), length))
    work = np.empty_like(wave)
    for i in range(0, len(rows), block):
        tile = rows[i:i+block]
        for j, inputs in enumerate(tile):
            if not isinstance(inputs, dict) or payload[1] not in inputs:
                raise ValueError("expected vibration waveform")
            if cwru:
                wave[j] = decode_signal(inputs)
                continue
            decode_signal(inputs, ims_out=wave[j])
            for k, name in enumerate(("rms_recent", "rms_relative"), 6):
                value = inputs[name]
                if type(value) not in (int, float) or not math.isfinite(value):
                    raise ValueError("invalid RMS summary")
                matrix[i+j, k] = value
        features(wave[:len(tile)], matrix[i:i+len(tile)], work[:len(tile)])
    if cwru:
        if not np.isfinite(matrix).all():
            raise ValueError("invalid CWRU features")
        return dict(ids=ids, x=matrix, cache_hits=0, y=np.asarray(targets, dtype=np.int64),
                    paths=CW_SCHEMA, sha256=digest)
    if model is not None:
        import drift
        result = np.empty((len(ids), projection.get("width", 2)))
        if old:
            for i, key in enumerate(keys):
                if key in old:
                    result[i] = old[key]
        if missing:
            result[missing] = drift.project(model, matrix)
        matrix = result
    if not full:
        projection["keys"] = keys
    return dict(ids=ids, x=matrix, cache_hits=len(ids)-len(missing),
                y=np.asarray(targets, dtype=np.float64), paths=SCHEMA, sha256=digest)
