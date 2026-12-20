"""CWRU low-energy representatives within class and autocorrelation strata. Validate every waveform, fit on representatives."""
from pathlib import Path

import numpy as np

import a_fast
from baselines.data import CW_SCHEMA, MAX_BYTES, decode_signal, read_dataset, sha256
from evidence import TrainingSplit
from ims_v30 import _CWRU, _parse, features


def _read(path, classes):
    """Read all identities and labels, including the rows not used by the solver."""
    path = Path(path)
    if not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_BYTES:
        raise ValueError("regular CWRU JSONL file of at most 128 MiB required")
    raw = path.read_bytes()
    ids, labels, waves = [], [], []
    pos = 0
    while pos < len(raw):
        start = pos
        end = raw.find(b"\n", start)
        if end < 0:
            end = len(raw)
        pos = end+1
        if end == start or (raw[start:start+1].isspace() and not raw[start:end].strip()):
            continue
        row = _parse(raw, start, end, False, _CWRU)
        if not isinstance(row, dict) or not {"id", "answer", "inputs"} <= row.keys():
            raise ValueError("missing CWRU fields")
        if (row["answer"] not in classes or not isinstance(row["inputs"], dict)
                or row["inputs"].keys() != {"cwru_f64le"}):
            raise ValueError("invalid CWRU class or waveform")
        ids.append(row["id"])
        labels.append(classes.index(row["answer"]))
        waves.append(decode_signal(row["inputs"]))
    if not waves:
        raise ValueError("empty A training data")
    return ids, np.asarray(labels), np.asarray(waves), sha256(raw)


def _representatives(waves, labels):
    # Local operating strata within each class. Use only time-domain summaries.
    # Spectral features for the actual model are evaluated after selection.
    desc = np.empty((len(waves), 2))
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        for i in range(0, len(waves), 32):
            x = waves[i:i+32]
            z = x-x.mean(axis=1, keepdims=True)
            energy = np.einsum("ij,ij->i", z, z)
            if (energy <= 0.).any() or (np.ptp(x, axis=1) == 0.).any():
                raise ValueError("constant vibration signal")
            lag = np.einsum("ij,ij->i", z[:, 2:], z[:, :-2])/energy
            desc[i:i+len(x)] = np.column_stack((lag, energy))
    if not np.isfinite(desc).all():
        raise ValueError("nonfinite A summary")
    keep = []
    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        if len(idx) <= 8:
            keep.extend(idx)
            continue
        # Traverse lag-two strata, independently of release order and identity.
        rows = desc[idx]
        idx = idx[np.lexsort((rows[:, 1], rows[:, 0]))]
        k = max(8, (len(idx)+3)//4)
        lo, hi = divmod(len(idx), k)
        sizes = lo+(np.arange(k) < hi)
        groups = np.repeat(np.arange(k), sizes)
        starts = np.cumsum(sizes)-sizes
        # Preserve weak signals in each shape stratum, including early
        # faults that would be overshadowed by high-energy waveforms.
        winners = np.lexsort((desc[idx, 1], groups))[starts]
        keep.extend(idx[winners])
    return np.sort(keep)


def splits(parent, data, state):
    """Preserve the full split digest and A append guard for every sampled fit."""
    meta = parent.meta
    if (meta["profile"] != "A" or meta["task"] != "classification"
            or meta["paths"] != CW_SCHEMA):
        raise ValueError("A classification checkpoint required")
    ids, y, wave, digest = _read(data.train_path, meta["classes"])
    used = _representatives(wave, y)
    x = np.empty((len(used), 102))
    for i in range(0, len(used), 32):
        tile = wave[used[i:i+32]]
        features(tile, x[i:i+len(tile)], np.empty_like(tile))
    val = read_dataset(data.validation_path, meta["task"], meta["classes"], CW_SCHEMA, extend=True)
    all_ids = ids+val["ids"]
    seen = set(map(a_fast._key, all_ids))
    if len(seen) != len(all_ids):
        raise ValueError("duplicate IDs or overlapping public splits")
    if not np.isfinite(x).all() or not np.isfinite(val["x"]).all():
        raise ValueError("incompatible A features")
    classes = len(meta["classes"])
    sampling = dict(method="class_lag2_low_energy", total=len(ids), selected=len(used),
                    full_by_class=np.bincount(y, minlength=classes).tolist(),
                    fit_by_class=np.bincount(y[used], minlength=classes).tolist())
    train = TrainingSplit(ids=[ids[i] for i in used], x=x, y=y[used], paths=CW_SCHEMA,
                          sha256=digest, cache_hits=0, condition=None, sampling=sampling)
    a_fast._write(state/a_fast.INDEX, digest, val["sha256"], seen)
    return train, val
