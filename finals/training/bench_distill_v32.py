"""C-only timing, numerical audit and leave-engine-out test of the student.

Use the v4 data root. Validation is read-only, including during timed runs.
"""
import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
from tempfile import TemporaryDirectory
from time import process_time
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"src"))
from baselines.data import flatten, read_dataset
from baselines.model import Model
from evidence import TrainingSplit
import device_state as fleet
import distill_v32 as student
import sysid_v30 as dynamics


def _teacher(s, counts, design, response):
    """Pre-reduction full regression for all three dynamic responses."""
    n = len(design)
    widths = counts//n+(np.arange(n) < counts % n)
    rate = np.zeros((n, 6))
    step = (widths[:-1]+widths[1:])/40.
    rate[1:] = np.diff(np.column_stack((design[:, :5], response[:, 8])), axis=0)/step[:, None]
    fir = np.column_stack((rate, np.vstack((np.zeros((1, 6)), rate[:-1]))))
    phi = np.column_stack((fir, design, np.abs(fir)))
    center = phi.mean(0)
    phi -= center
    gram, rhs = phi.T @ phi, phi.T @ response
    reference = response.mean(0)
    out = []
    for cols, ridge in ((np.arange(17), .005), (np.arange(67), .01),
                        (np.r_[0:32, 67:79], .005)):
        a = gram[np.ix_(cols, cols)]
        a.flat[::len(cols)+1] += ridge*n
        out.append(reference-center[cols] @ np.linalg.solve(a, rhs[cols]))
    return np.concatenate(out)


def fitted(path, cfg, action):
    stats = {}
    start = process_time()
    split = TrainingSplit(read_dataset(path, "regression", [], extend=True, stats=stats),
                          condition=stats)
    x, y = split["x"][:, :18], split["y"]
    base = Model("regression", split["paths"], [], x, y,
                 **{k: cfg[k] for k in ("hidden", "batch_size", "learning_rate", "seed")})
    base.meta["profile"] = "C"
    base.fit(x, y, cfg["epochs"])
    times = []
    original = student.fit
    def record(*args):
        start = process_time()
        result = original(*args)
        times.append(process_time()-start)
        return result
    with patch.object(student, "fit", record):
        model = fleet.fit(base, split, fleet.INITIAL[action])
    return model, dict(train_cpu=process_time()-start, distill_cpu=sum(times))


def predict(model, data, mode, audit=None):
    if mode == "teacher":
        _, x = flatten(data, extend=True)
        return float(model.predict(np.array([x]))[0])
    return student.predict(model, data, exact=mode == "reduced", audit=audit)


def compare(model, rows, repeats):
    modes = ["teacher", "reduced", "student"]
    samples = [r["inputs"] for r in rows]
    truth = np.array([r["answer"] for r in rows])
    out = {}
    audit = [{} for _ in rows]
    times = {k: [] for k in modes}
    for trial in range(repeats+1):
        for mode in (modes if trial % 2 else modes[::-1]):
            with (patch.object(dynamics, "observe", _teacher) if mode == "teacher"
                  else nullcontext()):
                start = process_time()
                values = np.array([predict(model, inputs, mode, info if trial == 0 and mode == "student" else None)
                                   for inputs, info in zip(samples, audit)])
                elapsed = process_time()-start
            if trial:
                times[mode].append(elapsed)
                np.testing.assert_array_equal(out[mode], values)
            out[mode] = values
    np.testing.assert_allclose(out["teacher"], out["reduced"], rtol=0., atol=1.e-7)
    diff = np.abs(out["student"]-out["teacher"])
    return dict(rows=len(truth), student_rows=sum(a["student"] for a in audit),
                curves=sum(a["curves"] for a in audit), teacher_curves=len(truth)*3,
                cpu={k: float(np.median(v)) for k, v in times.items()} if repeats else {},
                max_error_reduced=float(np.max(np.abs(out["reduced"]-out["teacher"]))),
                max_error_student=float(diff.max()), mean_error_student=float(diff.mean()),
                rmse={k: float(np.sqrt(np.mean((v-truth)**2))) for k, v in out.items()})


def run(data, folder, action, repeats):
    cfg = json.loads((data/"C/baselines/configs/C.json").read_bytes())
    train = data/"C/public/train.jsonl"
    raw = train.read_bytes().splitlines(keepends=True)
    rows = list(map(json.loads, raw))
    y = np.array([r["answer"] for r in rows])
    groups = fleet.sections(y)
    if len(groups) != 4:
        raise ValueError("expected four source engines")
    folds, carry = [], []
    for i, hold in enumerate(groups):
        path = folder/"fit.jsonl"
        path.write_bytes(b"".join(raw[k] for j, g in enumerate(groups) if i != j for k in g))
        model, times = fitted(path, cfg, action)
        folds.append(dict(fold=i, **times, **compare(model, [rows[k] for k in hold], 0)))
        if action == "A1":
            # After predicting the entire held engine with a frozen model,
            # separately simulate one four-label update, then score only
            # later flights. The public validation file is never released.
            batch = np.array([flatten(rows[k]["inputs"], extend=True)[1] for k in hold[:4]])
            released = TrainingSplit(x=fleet.project(model, batch), y=y[hold[:4]],
                                     projected=True, new=np.ones(4, dtype=bool), sha256="first")
            child = fleet.fit(model, released, fleet.UPDATE["A1"])
            report = compare(child, [rows[k] for k in hold[4:]], 0)
            carry.append(dict(fold=i, **report))
    model, times = fitted(train, cfg, action)
    path = folder/"model.npz"
    model.save(path)
    cold = Model.load(path)
    cold.meta["signal_v5"].pop("student")
    baseline = folder/"teacher.npz"
    cold.save(baseline)
    val = [json.loads(line) for line in (data/"C/public/validation.jsonl").read_bytes().splitlines()]
    output = compare(Model.load(path), val, repeats)
    return dict(action=action, fit=times, repeats=repeats, source_sha256=sha256(train.read_bytes()).hexdigest(),
                folds=folds, carry=carry, validation=output, model_bytes=path.stat().st_size,
                teacher_bytes=baseline.stat().st_size,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--action", default="A6")
    p.add_argument("--repeats", type=int, default=6)
    args = p.parse_args()
    with TemporaryDirectory() as tmp:
        print(json.dumps(run(args.data, Path(tmp), args.action, args.repeats),
                         allow_nan=False, indent=2))
