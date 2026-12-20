"""Same pinned ZIP and input releases. Isolate the cold model and later assimilation."""
from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from replay_transfer import replay


def records(folder, name):
    return list(map(json.loads, (folder/(name+".jsonl")).read_text().splitlines()))


def run(args):
    if args.worker:
        arm, device = args.worker

        def choose(frame):
            menu = json.loads(frame["messages"][-1]["content"])["choices"]
            name = "typed" if args.version in ("v25", "v26", "v27", "v28", "v29") else "population"
            return name if arm == "frozen" and name in menu else "hold"

        with TemporaryDirectory() as tmp:
            replay(args.data, args.version, args.output, Path(tmp), callback=choose, sparse=True,
                   held_device=int(device))
        return

    args.output.mkdir(mode=0o700, exist_ok=False)
    report = {}
    for arm in ("cpu", "frozen"):
        errors = []
        for device in range(4):
            base = args.live/f"{args.version}-{device}"
            if (base/"sdk").is_dir():
                base = base/"sdk"
            path = args.output/f"{arm}-{device}"
            subprocess.run([sys.executable, "-B", __file__, args.data, args.live, path,
                            "--version", args.version, "--worker", arm, str(device)], check=True)
            a, b = (records(p, "rounds") for p in (base, path))
            assert len(a) == len(b) == 10 and a[0]["parent_sha256"] == b[0]["parent_sha256"]
            assert records(base, "fold") == records(path, "fold")
            assert (base/"zip.sha256").read_bytes() == (path/"zip.sha256").read_bytes()
            assert all(x["state_saved"] and not x["fallback_reason"] for x in b)
            assert [x["round"] for x in b if x["model_adopted"]] == ([1] if arm == "frozen" else [])
            for key in ("train_sha256", "validation_sha256"):
                assert [x[key] for x in a] == [x[key] for x in b]
            scores = records(path, "scores")
            assert [x["n"] for x in scores] == [5]*5
            errors.append([x["rmse"] for x in scores])
        e = np.asarray(errors)
        report[arm] = dict(stages=np.sqrt((e**2).mean(0)).tolist(), per_device=errors,
                           pooled=float(np.sqrt((e**2).mean())), worst=float(e.max()))
    (args.output/"controls.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")


if __name__ == "__main__":
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for name in ("data", "live", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--version", choices=("v24", "v25", "v26", "v27", "v28", "v29"), default="v24")
    cli.add_argument("--worker", nargs=2, help="internal arm and device")
    run(cli.parse_args())
