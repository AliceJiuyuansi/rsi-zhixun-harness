"""Run both archived A ZIPs through contest_submission.predict.

Use OPENBLAS_NUM_THREADS=1 python training/bench_burst_sdk_v47.py DATA/A/public
The two acquisition blocks are train-only holdouts, not verified device IDs.
Seed 49 is a regression fixture selected on training signals to exercise
a changed decision. Both folds use the same transfer at three gains.
These synthetic shifts test the serving and audit paths, not official scores.
"""
from argparse import ArgumentParser
from base64 import b64encode
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np


def worker(data, root, version, tmp):
    archive = root/"dist"/f"lora_ver{version}.zip"
    checksum = sha256(archive.read_bytes()).hexdigest()
    assert f"{checksum}  {archive.name}" in (root/"SHA256SUMS").read_text().splitlines()
    with ZipFile(archive) as z:
        z.extractall(tmp)
    sys.path.insert(0, str(tmp/"src"))
    import a_fast
    import contest_submission
    import signals
    from baselines.data import decode_signal, CW_SCHEMA
    from baselines.model import Model
    from evidence import TrainingSplit
    from ims_v30 import features
    for mod in (a_fast, contest_submission, signals):
        assert Path(mod.__file__).is_relative_to(tmp/"src")
    labels = ["Normal", "Inner", "Ball", "Outer"]
    rows = [json.loads(line) for line in (data/"train.jsonl").read_bytes().splitlines()]
    waves = np.array([decode_signal(r["inputs"]) for r in rows])
    y = np.array([labels.index(r["answer"]) for r in rows])
    block = np.cumsum(np.r_[False, np.diff(y) < 0])
    assert np.array_equal(np.unique(block), [0, 1])
    result = {}
    for fold in (0, 1):
        use = block != fold
        x = np.empty((int(use.sum()), 102+getattr(signals, "BURST", 0)))
        train = waves[use]
        digest = sha256(train.tobytes()).hexdigest()
        features(train, x, np.empty_like(train))
        starter = Model("classification", CW_SCHEMA, labels, x[:, :6], y[use])
        starter.meta["profile"] = "A"
        fit = TrainingSplit(x=x, y=y[use], sha256="sha256:"+digest)
        model = signals.fit(starter, fit, signals.PLANS["A"]["A0"])
        directory = tmp/str(fold)
        directory.mkdir()
        model.save(directory/"model.npz")
        q = waves[~use]
        raw = np.fft.rfft(q-q.mean(1, keepdims=True))
        bins = np.arange(raw.shape[1])
        rng = np.random.default_rng(49)
        gain, phase = [np.interp(bins, np.linspace(0., bins[-1], 17), v)
                       for v in rng.normal(size=(2, 17))]
        for level in (.25, .5, 1.):
            changed = np.fft.irfft(raw*np.exp(level*(gain+1j*phase)))
            inputs = [{"cwru_f64le": b64encode(v.astype("<f8").tobytes()).decode()} for v in changed]
            pred = []
            for item in inputs:
                query = SimpleNamespace(task="classification", inputs=item, context={})
                output = contest_submission.predict(query, directory)
                assert [t["label"] for t in output] == labels
                pred.append(int(np.argmax([t["score"] for t in output])))
            target = y[~use]
            rec = dict(truth=target.tolist(), pred=pred)
            if version == 47:
                tail = b"".join((json.dumps(dict(id=str(i), inputs=v, answer=labels[k]))+"\n").encode()
                                for i, (v, k) in enumerate(zip(inputs, target)))
                parsed = list(a_fast._rows(tail, model.meta, set(), True))
                rec["audit"] = a_fast._race_audit(model.meta, parsed)
                scores = model.predict(np.array([v for v, _ in parsed]))
                np.testing.assert_array_equal(scores.argmax(1), pred)
            result[f"{fold}-{level}"] = rec
    return dict(checksum=checksum, result=result)


def verify(data, root):
    replies = []
    for version in (46, 47):
        cmd = [sys.executable, "-I", str(Path(__file__).resolve()), str(data),
               "--root", str(root), "--worker", str(version)]
        replies.append(json.loads(subprocess.check_output(cmd)))
    print("archives", [reply["checksum"] for reply in replies])
    old, new = [reply["result"] for reply in replies]
    counts = []
    for key, rec in new.items():
        assert old[key]["truth"] == rec["truth"]
        a, b, y = map(np.array, (old[key]["pred"], rec["pred"], rec["truth"]))
        check = rec["audit"]
        stats = [len(y), (a != y).sum(), (b != y).sum(), (a != b).sum(),
                 ((a != y) & (b == y)).sum(), ((a == y) & (b != y)).sum()]
        assert stats[3:] == [check[k] for k in ("changes", "fixed", "lost")]
        assert ((a == 3) & (y == 1)).sum() == check["previous_inner_as_outer"]
        counts.append(stats)
        print(key, *stats)
    total = np.sum(counts, axis=0)
    print("rows/errors46/errors47/changes/fixed/lost", *total)
    assert total[3] > 0


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    cli.add_argument("--worker", type=int, choices=(46, 47))
    args = cli.parse_args()
    if args.worker:
        with TemporaryDirectory() as tmp:
            print(json.dumps(worker(args.data, args.root, args.worker, Path(tmp))))
    else:
        verify(args.data, args.root)
