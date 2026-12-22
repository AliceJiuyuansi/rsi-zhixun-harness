"""A. Check appended validation rows before materializing the next training matrix.

The previous perfect score covers only an exact file prefix under an unchanged
checkpoint. Per-ID digests are used for split integrity, never as model inputs.
"""
from hashlib import sha256
from pathlib import Path

import numpy as np

from baselines.data import MAX_BYTES, flatten, json_value, read_dataset
from decision import VERSION
from evidence import TrainingSplit

INDEX = "cwru-ids-v25.bin"


def _key(identity):
    if not isinstance(identity, str) or not identity:
        raise ValueError("empty or invalid sample ID")
    return sha256(identity.encode()).digest()


def _seal(train, val, keys):
    return sha256((train + val).encode() + keys).digest()


def _write(path, train, val, seen):
    keys = b"".join(sorted(seen))
    path.write_bytes(_seal(train, val, keys) + keys)


def splits(parent, data, state):
    """Full check and normal supervised fit path, including after any new miss."""
    meta = parent.meta
    if meta["profile"] != "A" or meta["task"] != "classification":
        raise ValueError("A classification checkpoint required")
    args = meta["task"], meta["classes"], meta["paths"]
    from signals import BURST
    full = set(meta["classes"]) == {"Normal", "Outer", "Inner", "Ball"}
    mode = "burst47" if full else True
    train = TrainingSplit(read_dataset(data.train_path, *args, extend=mode), condition=None)
    if full and len(train["y"]) < 32 and "burst47" not in meta.get("signal_v5", {}).get("orders", {}):
        # Too few labels for the two-mode head. Keep the old layout.
        train["x"] = np.column_stack((train["x"][:, :6], train["x"][:, -96:]))
        mode = True
    val = read_dataset(data.validation_path, *args, extend=mode)
    for split in (train, val):
        if split["x"].shape[1] != (102+BURST if mode == "burst47" else 102) or not np.isfinite(split["x"]).all():
            raise ValueError("incompatible A features")
    ids = train["ids"] + val["ids"]
    seen = set(map(_key, ids))
    if len(seen) != len(ids):
        raise ValueError("overlapping public splits")
    _write(state / INDEX, train["sha256"], val["sha256"], seen)
    return train, val


def _previous(state, checkpoint, classes):
    receipt, index = state / "measured.json", state / INDEX
    if (not receipt.is_file() or receipt.is_symlink() or receipt.stat().st_size > 8192
            or not index.is_file() or index.is_symlink() or index.stat().st_size > 2**20):
        return None
    doc = json_value(receipt.read_bytes())
    m = doc["metrics"]
    if (doc["policy"] != VERSION or doc["checkpoint"] != checkpoint or m["macro_f1"] != 1.
            or m["accuracy"] != 1. or m["worst_loss"] != 0. or set(m["by_label"]) != set(classes)
            or any(v["recall"] != 1. or v["n"] < 1 for v in m["by_label"].values())
            or sum(x["n"] for x in m["by_label"].values()) != doc["val_n"]):
        return None
    payload = index.read_bytes()
    keys = payload[32:]
    if (len(keys) % 32 or len(keys) <= 32*doc["val_n"]
            or _seal(doc["train"], doc["val"], keys) != payload[:32]):
        return None
    return doc, {keys[i:i+32] for i in range(0, len(keys), 32)}


def _append(path, previous, size):
    path = Path(path)
    if (not path.is_file() or path.is_symlink() or type(size) is not int
            or not 0 < size <= path.stat().st_size <= MAX_BYTES):
        return None
    raw = path.read_bytes()
    if len(raw) < size or len(raw) > MAX_BYTES:
        return None
    hashed = sha256(memoryview(raw)[:size])
    if "sha256:" + hashed.hexdigest() != previous:
        return None
    if len(raw) > size and raw[size-1:size] != b"\n" and raw[size:size+1] != b"\n":
        return None
    tail = raw[size:]
    hashed.update(tail)
    return "sha256:" + hashed.hexdigest(), tail


def _rows(tail, meta, seen, validation):
    for line in tail.split(b"\n"):
        if not line.strip():
            continue
        row = json_value(line)
        if not isinstance(row, dict) or not {"id", "inputs", "answer"} <= row.keys():
            raise ValueError("expected id, inputs and answer")
        identity = _key(row["id"])
        if identity in seen:
            raise ValueError("repeated sample ID or overlapping splits")
        seen.add(identity)
        if (row["answer"] not in meta["classes"] or not isinstance(row["inputs"], dict)
                or row["inputs"].keys() != {"cwru_f64le"}):
            raise ValueError("invalid A class or waveform fields")
        # Even on hold, decode every new training signal and verify the v4
        # schema. Compute spectra for scoring or the optional training audit.
        burst = "burst47" in meta["signal_v5"].get("orders", {})
        paths, features = flatten(row["inputs"], extend="burst47" if validation and burst else validation)
        if paths != meta["paths"] or not np.isfinite(features).all():
            raise ValueError("incompatible A waveform")
        yield features, row["answer"]


def _race_audit(meta, rows):
    """Aggregate diagnostics for new training rows, never control the fit."""
    from signals import predict_head
    x = np.asarray([v for v, _ in rows])
    y = np.asarray([meta["classes"].index(k) for _, k in rows])
    h = meta["signal_v5"]
    layer = "carrier" if h["orders"].get("carrier") else "race"
    if h["orders"].get("harmonics"):
        layer = "harmonics"
    if h["orders"].get("burst47") and x.shape[1] > 102:
        layer = "burst47"
    old_order = {k: v for k, v in h["orders"].items() if k != layer}
    reference = dict(meta, signal_v5=dict(h, orders=old_order))
    previous = predict_head(reference, x).argmax(1)
    current = predict_head(meta, x).argmax(1)
    audit = {}
    if layer == "burst47":
        from signals import burst_check
        inner, _, outer = h["orders"]["race"]
        mode, phase = burst_check(x[:, 6:-96], h["orders"][layer])
        missed = (previous == outer) & (y == inner)
        audit = dict(previous_inner_as_outer=int(missed.sum()), previous_outer=int((previous == outer).sum()),
                     mode_hits=int((missed & mode).sum()), phase_hits=int((missed & phase).sum()),
                     weak_impacts=int((missed & (x[:, 6+47] <= 4.)).sum()),
                     no_evidence=int((missed & ~(mode | phase)).sum()),
                     distinct=h["orders"][layer]["distinct"])
    return dict(**audit, n=len(y), layer=layer, changes=int((current != previous).sum()),
                inner_as={k: int(((y == h["orders"]["race"][0]) & (current == i)).sum())
                          for i, k in enumerate(meta["classes"])},
                fixed=int(((current == y) & (previous != y)).sum()),
                lost=int(((current != y) & (previous == y)).sum()),
                errors={k: int(((y == i) & (current != y)).sum())
                        for i, k in enumerate(meta["classes"])})


def extend_ceiling(parent, data, state, checkpoint, report=None):
    """Return an exact updated measurement, or None to run the complete path."""
    meta = parent.meta
    if meta["profile"] != "A" or "signal_v5" not in meta:
        return None
    try:
        previous = _previous(state, checkpoint, meta["classes"])
        if previous is None:
            return None
        doc, seen = previous
        val = _append(data.validation_path, doc["val"], doc["sizes"]["val"])
        train = _append(data.train_path, doc["train"], doc["sizes"]["train"])
        if val is None or train is None:
            return None
    except (OSError, TypeError, ValueError, KeyError, AttributeError, RecursionError):
        return None
    # Measure only a verified append on a fitted spectral head. No raw
    # waveform, identifier or individual prediction enters the receipt.
    audit = report is not None and meta["signal_v5"].get("orders", {}).get("race")
    if audit and train[1]:
        rows = list(_rows(train[1], meta, seen, True))
        if rows:
            report["race_audit"] = _race_audit(meta, rows)
    else:
        for _ in _rows(train[1], meta, seen, False):
            pass
    additions = list(_rows(val[1], meta, seen, True))
    if additions:
        x = np.array([a for a, _ in additions])
        probs = parent.predict(x)
        if probs.shape != (len(x), len(meta["classes"])) or not np.isfinite(probs).all():
            raise ValueError("invalid A predictions")
        for k, (_, target) in zip(probs.argmax(1), additions, strict=True):
            if meta["classes"][k] != target:
                return None
            doc["metrics"]["by_label"][target]["n"] += 1
    _write(state / INDEX, train[0], val[0], seen)
    return dict(train=train[0], val=val[0], metrics=doc["metrics"], val_n=doc["val_n"]+len(additions),
                appended_validation=len(additions))
