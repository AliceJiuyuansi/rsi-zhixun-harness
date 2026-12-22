"""Recover A label accuracy from a local SDK replay using recorded sampler replies."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import check_ab_v23 as checks
from replay_transfer import ROOT


def verify(data, folder, version):
    from contest_harness.predict import serve_predictions
    archive = ROOT/"dist"/f"lora_ver{version}.zip"
    digest = sha256(archive.read_bytes()).hexdigest()
    assert f"{digest}  {archive.name}" in (ROOT/"SHA256SUMS").read_text().splitlines()
    assert digest == json.loads((folder/"summary.json").read_bytes())["archive"]
    previous = json.loads((folder/"private.json").read_bytes())["A"]
    replies = iter(json.loads(s) for s in (folder/"calls.jsonl").read_text().splitlines()[:10])
    labels = []

    def collect(predict, reader, writer):
        serve_predictions(predict, reader, writer)
        for output in writer.getvalue().splitlines():
            labels.append(max(json.loads(output)["outputs"], key=lambda k: k["score"])["label"])

    def choose(frame):
        rec = next(replies)
        assert frame["messages"] == rec["messages"]
        return rec["raw"]

    with TemporaryDirectory() as name:
        root = Path(name)
        with ZipFile(archive) as z:
            z.extractall(root)
        sys.path.insert(0, str(root/"src"))
        import baselines
        baselines.__path__.append(str(ROOT/"src/baselines"))
        with patch("contest_harness.predict.serve_predictions", collect), patch.object(checks, "choose", choose):
            trace = checks.replay(data, root/"A", "A", 475)
    assert next(replies, None) is None and len(labels) == 475
    assert previous["predictions"] == trace["predictions"]
    assert [r["checkpoint"] for r in previous["rounds"]] == [r["checkpoint"] for r in trace["rounds"]]
    rows = (data/"A/public/train.jsonl").read_bytes().splitlines()
    Random(23).shuffle(rows)
    errors = [pred != json.loads(row)["answer"] for pred, row in zip(labels, rows[-475:], strict=True)]
    return dict(version=version, n=len(labels), errors=[sum(errors[j:j+95]) for j in range(0, 475, 95)],
                digest=sha256(json.dumps(labels).encode()).hexdigest())


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("version", type=int, choices=[45, 46])
    print(json.dumps(verify(**vars(cli.parse_args()))))
