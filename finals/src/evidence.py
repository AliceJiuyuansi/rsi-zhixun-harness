"""Read-only aggregate evidence for public datasets."""
from baselines.data import read_dataset
import numpy as np


class TrainingSplit(dict):
    """Mark only the train side after checking both schemas and disjoint IDs."""


def load_splits(model, train_path, val_path):
    """Read both splits against the checkpoint schema."""
    try:
        meta = model.meta
        args = (meta["task"], meta["classes"], meta["paths"])
        train = read_dataset(train_path, *args)
        val = read_dataset(val_path, *args)
    except (KeyError, TypeError, AttributeError, OverflowError, RecursionError) as exc:
        raise ValueError("invalid dataset or model schema") from exc
    if not set(train["ids"]).isdisjoint(val["ids"]):
        raise ValueError("train and validation IDs overlap")
    return TrainingSplit(train), val


def _classification(classes, y, labels):
    n = len(classes)
    support = np.bincount(y, minlength=n)
    total = support + np.bincount(labels, minlength=n)
    hits = np.bincount(y[y == labels], minlength=n)
    observed = total > 0
    result = {
        "macro_f1": float(np.mean(2 * hits[observed] / total[observed])),
        "accuracy": float(np.mean(labels == y)),
        "by_label": {
            name: {"n": int(count), "recall": round(float(hit / count), 4) if count else None}
            for name, count, hit in zip(classes, support, hits)
        },
    }
    if "SevereFault" in classes:
        i = classes.index("SevereFault")
        result["severe_miss_rate"] = float((support[i] - hits[i]) / support[i]) if support[i] else None
    return result


def score(model, data):
    """Measure one split without changing the model."""
    x, y = data["x"], data["y"]
    if not len(x) or y.shape != (len(x),) or not np.isfinite(y).all():
        raise ValueError("expected one finite target per sample in a nonempty split")
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            predicted = model.predict(x)
            shape = (len(y), len(model.meta['classes'])) if model.meta['task'] == 'classification' else y.shape
            if predicted.shape != shape:
                raise ValueError('prediction shape mismatch')
            if not np.isfinite(predicted).all():
                raise ValueError("nonfinite prediction")
            if model.meta["task"] == "classification":
                return _classification(model.meta["classes"], y, predicted.argmax(axis=1))
            return _regression(y, predicted)
    except FloatingPointError as exc:
        raise ValueError("nonfinite score") from exc


def _regression(y, predicted):
    error = predicted - y
    # Include all ties at the split's first quartile.
    low = error[y <= np.quantile(y, 0.25)]
    return {
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "mae": float(np.mean(np.abs(error))),
        "bias": round(float(error.mean()), 4),
        "low_rul": {"n": int(low.size), "over_n": int(np.sum(low > 0)),
                    "bias": round(float(low.mean()), 4)},
    }


def _shift(train_x, val_x):
    """Signed mean changes in train SDs, using the baseline's constant fallback."""
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            scale = train_x.std(axis=0)
            constant = scale < 1e-12
            scale[constant] = 1
            z = (val_x.mean(axis=0) - train_x.mean(axis=0)) / scale
            magnitude = np.abs(z)
            top = np.argsort(-magnitude, kind="stable")[:5]
            return {
                "constant_n": int(constant.sum()),
                "mean_abs_z": round(float(magnitude.mean()), 4),
                "top_z": [[int(i), round(float(z[i]), 4)] for i in top],
            }
    except FloatingPointError as exc:
        raise ValueError("nonfinite feature shift") from exc


def diagnose(model, train, val):
    """Summarize splits, identifying shifted features only by zero-based index."""
    return {
        "train_n": len(train["y"]), "val_n": len(val["y"]),
        "train": score(model, train), "val": score(model, val),
        "shift": _shift(train["x"], val["x"]),
    }
