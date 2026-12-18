"""Paired ablations on public training trajectories. Run each arm in a fresh process."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from compare_v17 import summarize
from replay_engines import ROOT, replay


def run(data, folder, arm):
    archive = ROOT/"dist/lora_ver20.zip"
    digest = sha256(archive.read_bytes()).hexdigest()
    assert f"{digest}  {archive.name}" in (ROOT/"SHA256SUMS").read_text().splitlines()
    with ZipFile(archive) as z:
        z.extractall(folder)
    sys.path.insert(0, str(folder/"src"))
    import drift
    import kinetics
    if arm == "anchor":
        kinetics.select = lambda spec, anchor, *args: anchor
    if arm == "no_speed":
        kinetics.transport = lambda *args: None
    if arm == "single_review":
        drift.cross_review = lambda *args: None
    rows = [r for r in replay(data, folder, "A7", stress=5, matched=True) if r["schedule"]]
    assert len(rows) == 120
    return dict(arm=arm, archive=digest, **summarize(rows))


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("arm", choices=["full", "anchor", "no_speed", "single_review"])
    args = p.parse_args()
    with TemporaryDirectory() as td:
        print(json.dumps(run(args.data, Path(td), args.arm), allow_nan=False))
