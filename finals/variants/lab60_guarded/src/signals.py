"""CPU signal readouts. Public validation is scored separately and never used by fit."""
from copy import deepcopy
import numpy as np
from baselines.data import read_dataset
from evidence import TrainingSplit, score

WIDTH = {"A": 96, "B": 128, "C": 28}
# The choices per task differ in genuine fitted-model hyperparameters.
PLANS = {
    "A": {"A0": {"ridge": 10.0}, "A2": {"ridge": 1.0}, "A7": {"ridge": 30.0}},
    "B": {"A0": {"penalty": .080, "cap": .75}, "A2": {"penalty": .075, "cap": .45}},
    "C": {"A0": {"gamma": 3., "mlp": .55}, "A7": {"gamma": 5., "mlp": .75}},
}
METHOD = {"A": "频带与平方包络岭分类", "B": "对数频带岭回归", "C": "工况温差核回归"}


def features(signal, stats, *, centered=False):
    if signal.ndim == 1:
        x = signal if centered else signal - signal.mean()
        power = np.abs(np.fft.rfft(x)[1:]) ** 2
        if len(x) == 1024:
            envelope = np.abs(np.fft.rfft(x*x)[1:129]) ** 2
            energy = np.r_[power.reshape(64, -1).sum(1), envelope.reshape(32, -1).sum(1)]
        else:
            energy = power.reshape(128, -1).sum(1)
        return np.log(energy + 1e-12)
    # W controls, physically scaled. Fit the temperature response across time
    # bins, then retain only flight means for the nonlinear health readout.
    a, b, c, d = ((signal[:, :4] - [20000, .6, 70, 460]) / [14000, .2, 15, 50]).T
    w = np.column_stack([a, b, c, d, a*a, b*b, c*c, d*d, a*b, a*c, a*d, b*c, b*d, c*d,
                         a**3, b**3, c**3, d**3, a*a*c, b*b*c, c*c*a, c*c*b, a*b*c,
                         a*b*b, a*a*b, np.ones(len(a))])
    temp = signal[:, 6:8]  # X_s channels 02 and 03
    if stats is not None:
        stats["gram"] += w.T @ w
        stats["rhs"] += w.T @ temp
    return np.r_[w.mean(0), temp.mean(0)]


def splits(meta, data, state):
    task = meta["profile"]
    args = (meta["task"], meta["classes"], meta["paths"])
    stats = {"gram": np.zeros((26, 26)), "rhs": np.zeros((26, 2))} if task == "C" else None
    def cache(name):
        return state / (name + "-ims-v5.npz") if task == "B" else None
    train = TrainingSplit(read_dataset(data.train_path, *args, extend=True, stats=stats, cache=cache("train")))
    val = read_dataset(data.validation_path, *args, extend=True, cache=cache("val"))
    if not set(train["ids"]).isdisjoint(val["ids"]):
        raise ValueError("overlapping public splits")
    train["condition"] = stats
    for split in (train, val):
        if split["x"].shape[1] != len(meta["paths"]) + WIDTH[task] or not np.isfinite(split["x"]).all():
            raise ValueError("incompatible signal features")
    return train, val


def inputs(meta, split):
    if "signal_v5" in meta:
        return split
    return dict(split, x=split["x"][:, :len(meta["paths"])])


def design(x, task, head):
    z = x[:, -WIDTH[task]:]
    if task == "C":
        return z[:, -1:] - z[:, :-1] @ np.asarray(head["beta"])[:, None]
    return z


def kernel(z, head):
    delta = z - np.asarray(head["centers"])[None, :]
    return np.exp(-head["spec"]["gamma"] * delta**2)


def fit(parent, train, spec):
    if not isinstance(train, TrainingSplit):
        raise ValueError("fitting requires a verified training split")
    task = parent.meta["profile"]
    if task != "A":
        import drift
        return drift.fit(parent, train, spec)
    if spec not in PLANS[task].values():
        raise ValueError("unknown readout")
    child = deepcopy(parent)
    head = dict(spec=spec, train=train["sha256"])
    if task == "C":
        stats = train["condition"]
        head["beta"] = np.linalg.solve(stats["gram"] + .001*np.eye(26), stats["rhs"]).tolist()
    x = design(train["x"], task, head)
    mean, scale = x.mean(0), np.maximum(x.std(0), 1e-9)
    z = (x - mean) / scale
    y = train["y"]
    if task == "A":
        y = np.eye(len(parent.meta["classes"]))[y]
    else:
        head["max_rul"] = float(y.max())
    bias = y.mean(0)
    if task == "C":
        head["centers"] = z[:, 0].tolist()
        weights = np.linalg.solve(kernel(z, head) + .1*np.eye(len(z)), y - bias)
    else:
        penalty = spec["ridge"] if task == "A" else spec["penalty"] * z.size
        weights = np.linalg.solve(z.T @ z + penalty*np.eye(z.shape[1]), z.T @ (y-bias))
    head.update(mean=mean.tolist(), scale=scale.tolist(), bias=bias.tolist(), weights=weights.tolist())
    child.meta["signal_v5"] = head
    return child


def predict_head(meta, x):
    task, head = meta["profile"], meta["signal_v5"]
    if x.ndim != 2 or x.shape[1] != len(meta["paths"]) + WIDTH[task] or not np.isfinite(x).all():
        raise ValueError("missing signal features")
    z = (design(x, task, head) - head["mean"]) / head["scale"]
    output = (kernel(z, head) if task == "C" else z) @ head["weights"] + head["bias"]
    if task == "A":
        p = np.exp(output - output.max(1, keepdims=True))
        return p / p.sum(1, keepdims=True)
    return np.clip(output, 0, head["max_rul"])


def menu(meta, train_hash, metrics, recent, number):
    task = meta["profile"]
    head = meta.get("signal_v5", {})
    same = head.get("train") == train_hash
    opts: dict = {k: v for k, v in PLANS[task].items() if not same or head.get("spec") != v}
    if same or (task == "A" and metrics["macro_f1"] == 1):
        opts["A8"] = None
    if task == "A":
        error = [v["recall"] for v in metrics["by_label"].values()]
    else:
        error = [metrics["bias"], metrics["low_rul"]["bias"]]
    obs = dict(task=task, signal=METHOD[task], round=number, val=metrics.get("rmse", metrics.get("macro_f1")),
               **{"recall" if task == "A" else "bias_all_low": error},
               refit=not same, choices=opts)
    if recent:
        last = recent[-1]
        obs["last"] = [last["choice"], last["accepted"], last["gain_vs_parent"]]
    return opts, obs

def measure(model, val):
    """Use class recall or RUL quintiles as observable proxies, never as hidden stages."""
    if val.get("projected"):
        import drift
        return drift.measure(model, val)
    data = inputs(model.meta, val)
    result = score(model, data)
    if "macro_f1" in result:
        result["worst_loss"] = 1 - min(v["recall"] for v in result["by_label"].values() if v["n"])
    else:
        y = data["y"]
        errors = model.predict(data["x"]) - y
        groups = np.array_split(np.argsort(y, kind="stable"), min(5, len(y)))
        result["rul_rmse"] = [float(np.sqrt(np.mean(errors[idx]**2))) for idx in groups]
        result["worst_loss"] = max(result["rul_rmse"])
    return result


def guard(parent, child):
    # Prevent a small average improvement from hiding a large worst-group regression.
    tolerance = .02 if "macro_f1" in parent else .02 * parent["worst_loss"]
    return child["worst_loss"] <= parent["worst_loss"] + tolerance
