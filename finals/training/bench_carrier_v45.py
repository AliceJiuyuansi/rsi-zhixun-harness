"""A v44 and v45 paired holdouts with each release's own feature layout.

Run from finals with python training/bench_carrier_v45.py DATA/A/public.
Only training data define proxy groups, class partitions and perturbations.
The training order defines holdout folds only and is never a model input.
"""
from contextlib import redirect_stdout
from importlib.util import module_from_spec, spec_from_file_location
from itertools import product
import io
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
import audit_a41 as panel
import verify_a41 as extra
from evidence import _classification


def previous(name):
    spec = spec_from_file_location(name+"44", ROOT/"variants/lora_ver44/src"/(name+".py"))
    model = module_from_spec(spec)
    spec.loader.exec_module(model)
    return model


def cross():
    _, y, data, digest = panel.sample._read(Path(sys.argv[1])/"train.jsonl", panel.names)
    features = panel.fft(data)
    cycle = np.cumsum(np.r_[False, np.diff(y) < 0])
    part = np.zeros_like(cycle)
    for c in range(2):
        for lab in range(1, 4):
            idx = np.flatnonzero((cycle == c) & (y == lab))
            part[idx[len(idx)//2:]] = 1

    def classify(hold):
        i = np.flatnonzero(~hold)
        i = i[panel.sample._representatives(data[i], y[i])]
        model = panel.new(panel.TrainingSplit(x=features[i], y=y[i], sha256=digest))
        return panel.signals.predict_head(model, features[hold]).argmax(1)

    for lab in range(1, 4):
        hits = 0
        for mode in range(2):
            hold = (part == mode) & (y == lab)
            hits += int((classify(hold) == lab).sum())
        print("unseen", panel.names[lab], "correct", hits, "of", int((y == lab).sum()))
    values = []
    for choices in product((0, 1), repeat=3):
        hold = np.where(y == 0, cycle == 1, part != np.array([0, *choices])[y])
        output = classify(hold)
        values.append(_classification(panel.names, y[hold], output)["macro_f1"])
    print("mixed", len(values), "mean_f1", np.mean(values), "min_f1", min(values))


def run(version, signals, transform):
    report = io.StringIO()
    with patch.object(panel, "signals", signals), patch.object(extra, "signals", signals), \
            patch.object(panel, "features", transform), redirect_stdout(report):
        panel.probe()
        extra.verify()
        cross()
    print(version, "samples errors macro_f1")
    for line in report.getvalue().splitlines():
        fields = line.split()
        if fields[0] in ("unseen", "mixed", "new", "Selected:"):
            print(line)
        elif len(fields) == 6 and fields[1].isdigit():
            print(fields[0], fields[1], fields[3], fields[5])


if __name__ == "__main__":
    # The submitted A entry uses all rows via a_fast.splits. Reproduce
    # the old subset experiment only when explicitly requested.
    def paired():
        run("v44", previous("signals"), panel.features)
        run("v45", panel.signals, panel.features)

    if "--representatives" in sys.argv:
        paired()
    else:
        with patch.object(panel.sample, "_representatives", lambda x, y: np.arange(len(y))):
            paired()
