"""Read-only repeat rounds. Never reuse a model query or a sample prediction."""
import hashlib
import json
import math
from pathlib import Path


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate receipt field")
    return result


def _matches(path, digest):
    with path.open("rb") as source:
        return "sha256:" + hashlib.file_digest(source, "sha256").hexdigest() == digest


def receipt(rnd, checkpoint, version):
    """Skip decoding only an exact, previously verified single-action state.

    No writes to the SDK mount. Any incomplete receipt, changed parent or
    changed public file goes through the regular SDK workspace and checks.
    """
    if not getattr(rnd, "state_path", None):
        return None
    try:
        root = Path(rnd.state_path)
        source = root / "measured.json"
        if (root.is_symlink() or source.is_symlink() or not source.is_file()
                or source.stat().st_size > 8192):
            return None
        doc = json.loads(source.read_bytes(), object_pairs_hook=_unique)
        meta = doc["repeat"]
        if (type(doc["projection_bytes"]) != int or doc["policy"] != version or meta["profile"] != rnd.dataset_key
                or meta["task"] != rnd.task["task"] or meta["metric"] != rnd.task["metric"]
                or meta["parent"] != rnd.parent.artifact_id or not isinstance(meta["baseline"], dict)
                or type(meta["seed"]) != int or doc["val_n"] < 1
                or not math.isfinite(doc["metrics"][meta["metric"]])):
            return None
        if not (doc.get("voluntary_hold") or (
                doc["metrics"]["macro_f1"] == 1 if rnd.dataset_key == "A"
                else meta["trained_on"] == doc["train"])):
            return None
        inputs = (("train", Path(rnd.data.train_path)), ("val", Path(rnd.data.validation_path)))
        # Test both lengths before hashing either large file.
        if any(p.is_symlink() or not p.is_file() or not 0 < p.stat().st_size == doc["sizes"][key]
               for key, p in inputs):
            return None
        if (not checkpoint.is_symlink() and checkpoint.is_file() and _matches(checkpoint, doc["checkpoint"])
                and all(_matches(p, doc[key]) for key, p in inputs)):
            return doc
    except (AttributeError, KeyError, ValueError, TypeError, OSError, RecursionError, OverflowError):
        pass
    return None
