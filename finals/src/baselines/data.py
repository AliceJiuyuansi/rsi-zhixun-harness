"""Read only explicitly supplied public training/validation data."""
from functools import lru_cache
import base64
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
import re
import zlib

import numpy as np

MAX_BYTES = 128 * 1024 * 1024
FORBIDDEN_INPUTS = {"truerul", "normalizedrul", "remainingusefullife", "rul", "totalsnapshots"}


def sha256(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def json_value(raw):
    def reject(_):
        raise ValueError("nonfinite JSON number")
    return json.loads(raw, object_pairs_hook=unique_object, parse_constant=reject)


def decode_signal(inputs):
    """Return the waveform or time-major flight matrix, without using IDs or labels.

    A: 1024 drive-end samples at 12 kHz. B: all 20480 samples at 20 kHz,
    stored losslessly as thousandths. C: 512 chronological time bins, columns
    W[0:4] then X_s[0:14]. Only the first n % 512 bins have one extra sample.
    """
    if inputs.keys() == {"cwru_f64le"}:
        raw = base64.b64decode(inputs["cwru_f64le"], validate=True)
        signal = np.frombuffer(raw, "<f8").reshape(1024)
    elif inputs.keys() == {"ims_i16le_planes", "rms_relative", "rms_recent"}:
        decoder = zlib.decompressobj()
        raw = decoder.decompress(base64.b64decode(inputs["ims_i16le_planes"], validate=True), 40961)
        if len(raw) != 40960 or not decoder.eof or decoder.unused_data:
            raise ValueError("invalid IMS waveform")
        # The two byte planes are stored separately so DEFLATE can exploit repeated high bytes.
        planes = np.frombuffer(raw, np.uint8).reshape(2, 20480)
        # Reconstruct signed samples in int16 without a strided interleave copy.
        signal = (planes[0] + np.left_shift(planes[1], 8, dtype=np.int16)) / 1000.0
    elif inputs.keys() == {"flight_f64le", "sample_count"}:
        raw = base64.b64decode(inputs["flight_f64le"], validate=True)
        signal = np.frombuffer(raw, "<f8").reshape(512, 18)
    else:
        raise ValueError("unexpected signal fields")
    if not np.isfinite(signal).all():
        raise ValueError("nonfinite signal")
    return signal


def signal_features(inputs, signal=None, *, centered=False):
    """Replace this baseline with your own signal processing for training and prediction."""
    if signal is None:
        signal = decode_signal(inputs)
    if signal.ndim == 2:
        n = inputs["sample_count"]
        if type(n) is not int or n < len(signal):
            raise ValueError("invalid flight sample count")
        width, extra = divmod(n, len(signal))
        weights = width + (np.arange(len(signal)) < extra)
        values = np.average(signal, axis=0, weights=weights)
        names = [f"condition_{i:02d}" for i in range(4)] + [f"sensor_{i:02d}" for i in range(14)]
        return {k: round(float(v), 9) for k, v in zip(names, values)}
    x = signal if centered else signal - signal.mean()
    work = x*x
    rms = np.sqrt(work.mean())
    if not rms:
        raise ValueError("constant vibration signal")
    # Reuse one local buffer, retaining float64 and the reduction order.
    np.abs(x, out=work)
    crest, mean_abs = work.max()/rms, work.mean()
    np.divide(x, rms, out=work)
    np.square(work, out=work)
    np.square(work, out=work)
    kurtosis = work.mean()
    delta = work[:-1]
    np.subtract(x[1:], x[:-1], out=delta)
    np.square(delta, out=delta)
    features = dict(rms=rms, peak_to_peak=np.ptp(x), crest=crest,
                    kurtosis=kurtosis, mean_abs=mean_abs, diff_rms=np.sqrt(delta.mean()))
    result = {k: round(float(v), 9) for k, v in features.items()}
    if "ims_i16le_planes" in inputs:
        # Causal RMS summaries accompany each snapshot because prediction is stateless.
        result.update(rms_relative=inputs["rms_relative"], rms_recent=inputs["rms_recent"])
    return result


@lru_cache(maxsize=8)
def _signal_schema(names):
    return tuple(json.dumps([("key", k)], ensure_ascii=False, separators=(",", ":")) for k in names)


def flatten(inputs, *, extend=False, stats=None):
    paths, values = [], []
    def visit(value, path, depth):
        if depth > 16:
            raise ValueError("input nesting exceeds limit")
        if isinstance(value, dict):
            for key in sorted(value):
                if not isinstance(key, str) or re.sub(r"[^a-z0-9]", "", key.lower()) in FORBIDDEN_INPUTS:
                    raise ValueError("target-derived input field is not allowed")
                visit(value[key], path + [("key", key)], depth + 1)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, path + [("index", index)], depth + 1)
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            paths.append(json.dumps(path, ensure_ascii=False, separators=(",", ":")))
            values.append(float(value))
        else:
            raise ValueError("model inputs must contain finite numeric features only")
    if isinstance(inputs, dict) and ("cwru_f64le" in inputs or "ims_i16le_planes" in inputs or "flight_f64le" in inputs):
        signal = decode_signal(inputs)
        ims = "ims_i16le_planes" in inputs
        if ims:  # decode_signal owns a fresh float64 array for this row.
            signal -= signal.mean()
        inputs = signal_features(inputs, signal, centered=ims)
        # Only the known decoder constructs these flat keys. Cache the schema,
        # never measurements or answers, across single-sample predictions.
        names = tuple(sorted(inputs))
        paths = list(_signal_schema(names))
        for key in names:
            value = inputs[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError("invalid signal feature")
            values.append(float(value))
    elif extend:
        raise ValueError("expected v4 waveform")

    else:
        visit(inputs, [], 0)
    if not values or len(values) > 4096:
        raise ValueError("expected 1..4096 numeric features")
    if extend:
        from signals import features
        values.extend(features(signal, stats, centered=ims))
    return paths, values


def read_dataset(path, task, classes=None, expected_paths=None, *, extend=False, stats=None, cache=None, projection=None):
    path = Path(path)
    if not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_BYTES:
        raise ValueError("dataset must be a regular JSONL file no larger than 128 MiB")
    raw = path.read_bytes()
    ids, features, targets = [], [], []
    seen = set()
    paths = expected_paths
    # A cache entry is reusable only for the exact same public row and schema.
    # Never use hashes, labels, IDs or row positions as predictive features.
    old, keys = {}, []
    projected = projection is not None
    digest = None
    if projected:
        old = projection["lookup"]
        prior_keys = iter(())
        # For an exact, newline-bounded prefix the ordered keys are already
        # known. Continue the same SHA-256 over the suffix, even on a miss.
        n, expected = projection.get("prefix", (0, None))
        if 0 < n <= len(raw) and (n == len(raw) or raw[n-1:n] == b"\n"):
            h = hashlib.sha256(memoryview(raw)[:n])
            if "sha256:" + h.hexdigest() == expected:
                prior_keys = iter(old)
            h.update(memoryview(raw)[n:])
            digest = "sha256:" + h.hexdigest()
    elif cache is not None and cache.is_file():
        try:
            with np.load(cache, allow_pickle=False) as saved:
                matrix, hashes = saved["x"], saved["hashes"]
                if matrix.shape == (len(hashes), 136) and np.isfinite(matrix).all():
                    old = dict(zip(hashes.astype(str).tolist(), matrix))
        except (OSError, KeyError, ValueError, EOFError):
            old = {}
    hits = 0
    lines = (s.rstrip(b"\r\n") for s in BytesIO(raw)) if projected else raw.decode("utf-8").splitlines()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        if isinstance(line, bytes):
            keys.append(next(prior_keys, None) or hashlib.sha256(line).digest()[:16])
            if keys[-1] in old:
                # The exact row was validated on a previous pass. Elide only
                # the base64 payload, still reading the actual ID and target.
                for marker in (b'"ims_i16le_planes":"', b'"flight_f64le":"'):
                    pos = line.find(marker, 0, 512)
                    if pos < 0:
                        continue
                    start = pos + len(marker)
                    end = line.find(b'"', start)
                    if end > start and line.find(b"\\", start, end) < 0:
                        line = line[:start] + line[end:]
                    break
        row = json_value(line)
        if not isinstance(row, dict) or not {"id", "inputs", "answer"} <= set(row):
            raise ValueError(f"line {number}: id, inputs and answer are required")
        identity = row["id"]
        if not isinstance(identity, str) or not identity or identity in seen:
            raise ValueError(f"line {number}: sample IDs must be nonempty and unique")
        if isinstance(line, str) and cache is not None:
            keys.append(hashlib.sha256(line.encode()).hexdigest())
        if keys and keys[-1] in old:
            current_paths, values = paths, old[keys[-1]]
            hits += 1
        else:
            current_paths, values = flatten(row["inputs"], extend=extend, stats=stats)
            if projected and projection["model"] is not None:
                import drift
                values = drift.project(projection["model"], np.asarray([values]))[0]
        if paths is None:
            paths = current_paths
        if current_paths != paths:
            raise ValueError(f"line {number}: feature schema changed")
        answer = row["answer"]
        if task == "classification":
            if not isinstance(answer, str) or not classes or answer not in classes:
                raise ValueError(f"line {number}: label is outside the configured class list")
            target = classes.index(answer)
        elif task == "regression":
            if isinstance(answer, bool) or not isinstance(answer, (float, int)) or not math.isfinite(answer) or answer < 0:
                raise ValueError(f"line {number}: RUL must be a finite nonnegative number")
            target = float(answer)
        else:
            raise ValueError("unsupported task")
        ids.append(identity); seen.add(identity); features.append(values); targets.append(target)
    if not ids:
        raise ValueError("dataset is empty")
    matrix = np.asarray(features, dtype=np.float64)
    if projected:
        projection["keys"] = keys
    if cache is not None and hits != len(ids):
        np.savez(cache, hashes=np.array(keys, dtype="S64"), x=matrix)
    return {"ids": ids, "x": matrix, "cache_hits": hits,
            "y": np.asarray(targets, dtype=np.int64 if task == "classification" else np.float64),
            "paths": paths, "size": len(raw), "sha256": digest or sha256(raw)}
