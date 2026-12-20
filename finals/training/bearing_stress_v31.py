"""After the B architecture is locked, vary batch size and withheld rows. No supervision."""
from argparse import ArgumentParser
from pathlib import Path
import json
import os
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from bearing_oracle_v31 import ROOT, build_parent, digest, simulate, summary

SEEDS = [310083, 310085, 310091, 310093, 310096]
WIDTHS = [39, 52, 65, 78, 91, 104, 117, 130, 156]


def run(args):
    import signals
    from baselines.data import read_dataset
    from evidence import TrainingSplit
    path = args.data/"B"
    cfg = json.loads((path/"baselines/configs/B.json").read_text())
    sp, val = [read_dataset(path/"public"/(f+".jsonl"), "regression", [], extend=True)
               for f in ["train", "validation"]]
    x, y = sp["x"], sp["y"]
    traces = []
    widths, seeds = WIDTHS, SEEDS
    if args.shifted:
        widths = [46, 58, 71, 85, 99, 114, 122, 139, 148]
        seeds = [311101, 311107, 311111, 311119, 311123]
    for width in widths:
        stop = len(y)-(width//2 if args.shifted else 0)
        cut = stop-5*width
        parent = build_parent((x, y), np.arange(cut), cfg, sp["paths"])
        train = TrainingSplit(x=x[:cut], y=y[:cut], sha256=digest(x[:cut].tobytes()))
        first = signals.fit(parent, train, signals.PLANS["B"]["A2"])
        blocks = np.arange(cut, stop).reshape(5, width)
        for seed in seeds:
            rng = np.random.default_rng(seed)
            test = [np.sort(rng.choice(rows, (width+4)//5, replace=False)) for rows in blocks]
            results = {k:simulate(first, (x,y), blocks, test, val,
                                  "A2" if k == "legacy" else k, "stress", reference=k == "legacy")
                       for k in ("legacy", "A0", "A2", "A4")}
            traces.append(dict(seed=seed, width=width, results=results))
    def compare(items):
        table = summary(items)
        for k, row in table.items():
            for key in ("pooled", "stages", "final", "historical"):
                dif = np.asarray([np.subtract(a["results"][k][key], a["results"]["legacy"][key])
                                  for a in items])
                row[key+"_wins"] = (dif < -1.e-6).sum(0).tolist()
                row[key+"_losses"] = (dif > 1.e-6).sum(0).tolist()
                row[key+"_max_delta"] = dif.max(0).tolist()
        return table
    report = dict(archive=args.sha, seed=cfg["seed"], train=sp["sha256"], validation=val["sha256"],
                  all=compare(traces),
                  by_width={w:compare([t for t in traces if t["width"] == w]) for w in widths},
                  runs=traces)
    args.output.write_text(json.dumps(report, allow_nan=False)+"\n")
    for k,v in report["all"].items():
        print(k, np.round(v["stages"]), np.round([v["pooled"],v["final"],v["historical"]]),
              v["pooled_wins"], v["pooled_losses"], v["final_wins"], v["historical_wins"])


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--shifted", action="store_true", help="shift the end and use fresh block sizes and seeds")
    args = parser.parse_args()
    z = ROOT/"dist/lora_ver31.zip"
    args.sha = digest(z.read_bytes())
    if args.sha+"  "+z.name not in (ROOT/"SHA256SUMS").read_text().splitlines():
        raise ValueError("unregistered release")
    with TemporaryDirectory() as tmp:
        with ZipFile(z) as f:
            f.extractall(tmp)
        sys.path.insert(0, str(Path(tmp)/"src"))
        run(args)
