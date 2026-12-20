"""On shifted B windows query the sampler for each update. Freeze the starting action."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import json
import os
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from bearing_oracle_v31 import ROOT, build_parent, digest, simulate, summary
from evaluate_v15 import service
from replay_transfer import append


def run(args, proc):
    import bearing_v31 as b
    import selector
    import signals
    from baselines.data import read_dataset
    from evidence import TrainingSplit

    locked = json.loads(args.shifted.read_bytes())
    if locked["archive"] != args.sha:
        raise ValueError("mismatched ZIP")
    path = args.data/"B"
    cfg = json.loads((path/"baselines/configs/B.json").read_text())
    sp, val = [read_dataset(path/"public"/(f+".jsonl"), "regression", [], extend=True)
               for f in ["train", "validation"]]
    if sp["sha256"] != locked["train"] or val["sha256"] != locked["validation"]:
        raise ValueError("source data changed")
    x, y = sp["x"], sp["y"]
    uri = json.loads(args.weights.read_bytes())["uri"] if args.execute else None
    calls = args.output/"replies.jsonl"
    prior = iter(list(map(json.loads, calls.read_text().splitlines())) if calls.is_file() else [])
    proposals, selected = [], []

    def policy(parent, train, options):
        state = dict(task="B", signal="update", new=int(train["new"].sum()), word=True, compact=True,
                     route=True, robust=True, choices=dict(options, A8=None), **b.evidence(parent, train))
        state = selector.small(state)
        messages = selector.transfer_messages(state)
        mapping = {selector.names(state)[k]:k for k in state["choices"]}
        reply = next(prior, None)
        if reply is None:
            if args.execute:
                print(json.dumps([messages]), file=proc.stdin, flush=True)
                reply = json.loads(proc.stdout.readline())
            else:
                reply = dict(messages=messages, model=None, raw="track")
            append(calls, reply)
        if reply["messages"] != messages or reply["model"] != uri:
            raise ValueError("prompt or sampler mismatch")
        label, why = selector.parse_method(reply["raw"], mapping)
        k = mapping[label] if not why else "A8"
        proposals.append(k if not why else "invalid")
        return k

    prev = None
    for row in locked["runs"]:
        width = row["width"]
        if prev != width:
            stop = len(y)-width//2
            cut = stop-5*width
            parent = build_parent((x,y), np.arange(cut), cfg, sp["paths"])
            train = TrainingSplit(x=x[:cut],y=y[:cut],sha256=digest(x[:cut].tobytes()))
            first = signals.fit(parent,train,signals.PLANS["B"]["A2"])
            blocks = np.arange(cut,stop).reshape(5,width)
            prev = width
        rng = np.random.default_rng(row["seed"])
        test = [np.sort(rng.choice(g, (width+4)//5, replace=False)) for g in blocks]
        result = simulate(first, (x,y), blocks, test, val, policy, "shifted")
        if not args.execute and result != row["results"]["A2"]:
            raise ValueError("fixed track control does not reproduce the recorded path")
        if result["stages"][0] != row["results"]["legacy"]["stages"][0]:
            raise ValueError("mismatched starting state")
        selected.append(dict(width=width, seed=row["seed"], choices=proposals[-4:],
                             results=dict(legacy=row["results"]["legacy"], policy=result)))
    if next(prior, None) is not None or len(proposals) != 4*len(selected):
        raise ValueError("wrong number of responses")
    agg = summary(selected)
    wins = {k:int(sum(t["results"]["policy"][k] < t["results"]["legacy"][k]-1.e-6
                      for t in selected)) for k in ("pooled","final","historical")}
    out = dict(archive=args.sha, live=args.execute, calls=digest(calls.read_bytes()), summary=agg,
               shifted=digest(args.shifted.read_bytes()), choices=Counter(proposals), wins=wins, runs=selected)
    (args.output/"summary.json").write_text(json.dumps(out, allow_nan=False)+"\n")
    print(json.dumps({k:v for k,v in out.items() if k!="runs"}))


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for key in ("data", "shifted", "output"):
        parser.add_argument(key, type=Path)
    for key in ("weights","python","tokenizer"):
        parser.add_argument("--"+key, type=Path)
    parser.add_argument("--execute",action="store_true", help="use the paid sampler, 4 calls per window")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    z = ROOT/"dist/lora_ver31.zip"
    args.sha = digest(z.read_bytes())
    if args.sha+"  "+z.name not in (ROOT/"SHA256SUMS").read_text().splitlines():
        raise ValueError("unverified sampler release")
    if args.execute and (not args.weights or
                         json.loads(args.weights.with_name("config.json").read_bytes())["archive"] != args.sha):
        raise ValueError("sampler must match the release ZIP")
    args.version = "v31"
    args.policy = "live" if args.execute else "dry"
    with TemporaryDirectory() as tmp, service(args) as proc:
        with ZipFile(z) as f:
            f.extractall(tmp)
        sys.path.insert(0,str(Path(tmp)/"src"))
        run(args,proc)
