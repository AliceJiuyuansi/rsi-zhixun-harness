"""Read only explicitly supplied public training/validation data."""
from functools import lru_cache
import base64
import binascii
import hashlib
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


def decode_signal(inputs, *, ims_out=None):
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
        raw = decoder.decompress(binascii.a2b_base64(inputs["ims_i16le_planes"], strict_mode=True), 40961)
        if len(raw) != 40960 or not decoder.eof or decoder.unused_data:
            raise ValueError("invalid IMS waveform")
        # The two byte planes are stored separately so DEFLATE can exploit repeated high bytes.
        planes = np.frombuffer(raw, np.uint8).reshape(2, 20480)
        # Reconstruct signed samples in int16 without a strided interleave copy.
        packed = np.left_shift(planes[1], 8, dtype=np.int16)
        packed += planes[0]
        signal = np.divide(packed, 1000.0, out=ims_out)
    elif inputs.keys() == {"flight_f64le", "sample_count"}:
        raw = base64.b64decode(inputs["flight_f64le"], validate=True)
        signal = np.frombuffer(raw, "<f8").reshape(512, 18)
    else:
        raise ValueError("unexpected signal fields")
    if "ims_i16le_planes" not in inputs and not np.isfinite(signal).all():
        raise ValueError("nonfinite signal")
    return signal


def signal_features(inputs, signal=None):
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
    x = signal - signal.sum()/len(signal)
    rms = np.sqrt((x*x).sum()/len(x))
    if not rms:
        raise ValueError("constant vibration signal")
    absolute = np.abs(x)
    delta = np.diff(x)
    squared = np.square(x/rms)
    features = dict(rms=rms, peak_to_peak=np.ptp(x), crest=absolute.max()/rms,
                    kurtosis=np.square(squared).sum()/len(x), mean_abs=absolute.sum()/len(x),
                    diff_rms=np.sqrt(np.square(delta).sum()/len(delta)))
    result = {k: round(float(v), 9) for k, v in features.items()}
    if "ims_i16le_planes" in inputs:
        # Causal RMS summaries accompany each snapshot because prediction is stateless.
        result.update(rms_relative=inputs["rms_relative"], rms_recent=inputs["rms_recent"])
    return result


@lru_cache(maxsize=8)
def _signal_schema(names):
    return tuple(json.dumps([("key", k)], ensure_ascii=False, separators=(",", ":")) for k in names)


CW_SCHEMA = list(_signal_schema(("crest", "diff_rms", "kurtosis", "mean_abs", "peak_to_peak", "rms")))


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
        counts = inputs.get("sample_count")
        inputs = signal_features(inputs, signal)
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
        if extend == "burst47":
            from signals import burst
            values.extend(burst(((signal-signal.mean())**2)[None])[0])
        values.extend(features(signal, stats, counts) if signal.ndim == 2 else features(signal, stats))
    return paths, values


def _flight_history(raw, prior):
    """Read every ID and target. Elide only previously validated flight payloads."""
    start = 0
    marker = b'"flight_f64le":"'
    for _ in prior:
        end = raw.index(b"\n", start)
        offset = raw.find(marker, start, min(start+512, end))
        if offset >= 0:
            pos = offset + len(marker)
            close = raw.find(b'"', pos, end)
            if close > pos and raw.find(b"\\", pos, close) < 0:
                yield raw[start:pos] + raw[close:end]
                start = end+1
                continue
        yield raw[start:end]
        start = end+1
    yield from raw[start:].split(b"\n")


def _vibration(path, projection, *, classes=None):
    # SDK projections are immutable. Map the raw bytes during this call only,
    # so large IMS splits need neither a full copy nor thousands of row copies.
    import mmap
    import ims_v30
    with path.open("rb") as stream:
        try:
            raw = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ)
        except (ValueError, OSError):
            raw = stream.read()
            return ims_v30.read(raw, projection, classes=classes)
        try:
            return ims_v30.read(raw, projection, classes=classes)
        finally:
            try:
                raw.close()
            except BufferError:
                # An invalid row's traceback still owns a view. Let it
                # release the mapping without masking the validation error.
                pass


def read_dataset(path, task, classes=None, expected_paths=None, *, extend=False, stats=None, cache=None, projection=None):
    path = Path(path)
    if not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_BYTES:
        raise ValueError("dataset must be a regular JSONL file no larger than 128 MiB")
    if (extend and task == "classification" and expected_paths == CW_SCHEMA and classes
            and cache is None and stats is None and projection is None):
        return _vibration(path, dict(model=None, lookup={}, full=True, burst=extend == "burst47"), classes=classes)
    if (extend and task == "regression" and (projection is not None or (cache is None and stats is None))
            and expected_paths is not None and len(expected_paths) == 8):
        import ims_v30
        if expected_paths == ims_v30.SCHEMA:
            if projection is not None:
                return _vibration(path, projection)
            # Full B reads (including independent candidate validation) need all 136
            # features. Never reuse a projection or keep any row from a previous call.
            return _vibration(path, dict(model=None, lookup={}, full=True))
    raw = path.read_bytes()
    ids, features, targets = [], [], []
    seen = set()
    paths = expected_paths
    # A cache entry is reusable only for the exact same public row and schema.
    # Never use hashes, labels, IDs or row positions as predictive features.
    old, keys = {}, []
    projected = projection is not None
    if projected:
        old = projection["lookup"]
    elif cache is not None and cache.is_file():
        try:
            with np.load(cache, allow_pickle=False) as saved:
                matrix, hashes = saved["x"], saved["hashes"]
                width = 102 if task == "classification" else 136
                if (extend and expected_paths is not None and matrix.shape == (len(hashes), width)
                        and hashes.ndim == 1 and hashes.dtype == np.dtype("S64")
                        and np.isfinite(matrix).all()):
                    old = dict(zip(hashes.astype(str).tolist(), matrix))
        except (OSError, KeyError, ValueError, EOFError):
            old = {}
    missing = []
    hits = 0
    # Hash exact bytes before decoding. For an unchanged cached row, parse
    # only the metadata around the large, already validated waveform.
    prior, file_hash = (), None
    if (projected and old and extend and task == "regression" and paths is not None
            and len(paths) == 18 and projection.get("digest")):
        # Only an exact whole-prefix match can reuse ordered projection keys.
        from ims_v30 import _prefix
        prior, file_hash = _prefix(raw, old, projection["digest"])
    lines = _flight_history(raw, prior) if prior else raw.split(b"\n")
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        if number <= len(prior):
            keys.append(prior[number-1])
        elif projected or cache is not None:
            line = line.rstrip(b"\r")
            digest = hashlib.sha256(line)
            keys.append(digest.digest()[:16] if projected else digest.hexdigest())
            if keys[-1] in old:
                # The exact row was validated on a previous pass. Elide only
                # the base64 payload, still reading the actual ID and target.
                for marker in (b'"cwru_f64le":"', b'"ims_i16le_planes":"', b'"flight_f64le":"'):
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
        if keys and keys[-1] in old:
            current_paths, values = paths, old[keys[-1]]
            hits += 1
        else:
            current_paths, values = flatten(row["inputs"], extend=extend, stats=stats)
            if projected and projection["model"] is not None:
                missing.append(len(features))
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
    if missing:
        # One vectorized projection for newly released rows. Preserve the
        # order and the exact previous values for every cache hit.
        import drift
        batch = np.asarray([features[i] for i in missing], dtype=np.float64)
        for i, row in zip(missing, drift.project(projection["model"], batch, serving=projection.get("serving", False)), strict=True):
            features[i] = row
    matrix = np.asarray(features, dtype=np.float64)
    if projected:
        projection["keys"] = keys
    if cache is not None and hits != len(ids):
        np.savez(cache, hashes=np.array(keys, dtype="S64"), x=matrix)
    return {"ids": ids, "x": matrix, "cache_hits": hits,
            "y": np.asarray(targets, dtype=np.int64 if task == "classification" else np.float64),
            "paths": paths, "sha256": file_hash or sha256(raw)}
