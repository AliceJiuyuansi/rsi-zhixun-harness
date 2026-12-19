"""Score the public validation trajectory with four and three source devices.

There are five correlated fits of the same validation device. No validation
label enters a fit, a cold correction, or a subsequent calibration update.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from unseen_v22 import ROOT, by_age, evaluate, freeze, verify


def run(data, tmp, action):
    src = data/"C/public"
    raw = (src/"train.jsonl").read_bytes().splitlines(keepends=True)
    train_y = [row["answer"] for row in map(json.loads, raw)]
    units = np.split(np.arange(len(raw)), np.flatnonzero(np.diff(train_y) > 0)+1)
    if len(units) != 4:
        raise ValueError("expected four training units")
    validation = (src/"validation.jsonl").read_bytes()
    rows = list(map(json.loads, validation.splitlines()))
    features = [r["inputs"] for r in rows]
    targets = np.array([r["answer"] for r in rows])
    if not np.all(np.diff(targets) < 0):
        raise ValueError("expected one ordered validation trajectory")
    cfg = json.loads((data/"C/baselines/configs/C.json").read_bytes())
    for omit in (None, 0, 1, 2, 3):
        fit = b"".join(raw[i] for k, g in enumerate(units) if k != omit for i in g)
        folder = tmp/str(omit)
        folder.mkdir()
        receipt = freeze(folder, cfg, fit, validation, action)
        pred = evaluate(folder, features, 260731)
        yield dict(excluded=omit, train=sha256(fit).hexdigest(), validation=sha256(validation).hexdigest(),
                   **receipt, bands=by_age(pred, targets))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("version", choices=("lora_ver21", "lora_ver22", "lora_ver23", "lora_ver24", "lora_ver25", "lora_ver26"))
    cli.add_argument("--action", choices=("A5", "A7"), default="A5")
    args = cli.parse_args()
    archive = ROOT/"dist"/(args.version+".zip")
    digest = sha256(archive.read_bytes()).hexdigest()
    verify(ROOT, args.version, digest)
    with TemporaryDirectory() as tmp:
        with ZipFile(archive) as z:
            z.extractall(tmp)
        sys.path.insert(0, str(Path(tmp)/"src"))
        print(json.dumps(dict(version=args.version, sha256=digest, action=args.action,
                              results=list(run(args.data, Path(tmp), args.action))), allow_nan=False))
