"""Bind the B oracle to a new shared sampler, preserving all A/C examples from v30."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from zipfile import ZipFile

from context_v21 import ROOT, packaged_selector


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def payload(value):
    return (json.dumps(value, ensure_ascii=False, allow_nan=False)+"\n").encode()


def validate(selector, row):
    obs = row["obs"]
    if (obs["task"] != row["task"] or row["split"] not in ("train", "dev")
            or row["label"] not in obs["choices"] or not obs.get("word")):
        raise ValueError("invalid task, partition or target")
    prompt = sha256(selector.dump(selector.transfer_messages(obs)).encode()).hexdigest()
    if row.get("prompt", prompt) != prompt:
        raise ValueError("prompt mismatch")
    if row["task"] == "B":
        risks = row["effective"]
        if (set(risks) != set(obs["choices"]) or "A8" not in risks
                or not all(math.isfinite(v) and v >= 0 for v in risks.values())):
            raise ValueError("invalid counterfactual risks")
        row.setdefault("before", risks["A8"])
        row["prompt"] = prompt
    if row["prompt"] != prompt:
        raise ValueError("invalid inherited prompt")


def quota(rows, limit):
    """Draw only B training prompts; keep all reference prompts out of the sampler's choices."""
    if not limit:
        return rows
    groups = defaultdict(list)
    for r in rows:
        obs = r["obs"]
        kind = "retry" if obs.get("failed") else obs["signal"]
        group = (kind, r["label"])
        risk = r["effective"]
        best = risk[r["label"]]
        alt = min((v for k, v in risk.items() if k != r["label"]), default=best)
        margin = (alt-best)/max(alt, 1.e-9)
        groups[group].append((-margin, r["prompt"], r))
    queues = []
    for group, pool in sorted(groups.items()):
        ordered = [item[2] for item in sorted(pool, key=lambda t: t[:2])]
        queues.append(ordered)
    # Cycle through labels within each menu until each pool is exhausted.
    drawn = [pool[j] for j in range(max(map(len, queues))) for pool in queues if j < len(pool)]
    if limit <= len(drawn):
        return drawn[:limit]
    return drawn + [dict(drawn[i % len(drawn)], id=f"repeat-{i}-"+drawn[i % len(drawn)]["id"])
                    for i in range(limit-len(drawn))]


def build(args):
    selector, archive = packaged_selector(31)
    # sampler.py imports from the checkout. It must agree with the exact contest release.
    with ZipFile(ROOT/"dist/lora_ver31.zip") as z:
        for key in ("src/selector.py", "src/baselines/data.py"):
            if z.read(key) != (ROOT/key).read_bytes():
                raise ValueError("selector differs from release ZIP")
    source = load(args.prior/"audit.json")
    if (source["policy"] != "lora_ver30" or source["resample"]["strategy"] != "focused"
            or source["sha256"] != digest(args.prior/"meta.json")
            or source["trace_sha256"] != digest(args.prior/"traces.json")
            or source["archive"] != digest(ROOT/"dist/lora_ver30.zip")):
        raise ValueError("invalid v30 reference")
    oracle = load(args.oracle)
    if oracle["archive"] != archive:
        raise ValueError("B oracle must come from the release ZIP")
    prior, rows = load(args.prior/"meta.json"), load(args.bpanel)
    if (not rows or any(r["task"] != "B" for r in rows)
            or len(set(r["id"] for r in rows)) != len(rows)):
        raise ValueError("expected B-only inputs with unique IDs")
    for row in rows:
        validate(selector, row)
    train = [r for r in rows if r["split"] == "train"]
    dev = [r for r in rows if r["split"] == "dev"]
    if not train or not dev or {r["prompt"] for r in train} & {r["prompt"] for r in dev}:
        raise ValueError("need disjoint B train and dev prompts")
    if args.min_spread is not None:
        # When every candidate is rejected, holding and attempting any candidate have
        # identical post-review risk. Do not treat each tie as evidence for a hold.
        train = [r for r in train if r["obs"]["signal"] != "update" or
                 max(r["effective"].values()) > (1+args.min_spread)*min(r["effective"].values())]
    if args.forward_init:
        # Only contiguous prefixes from bearing_oracle_v31.start(forward=True).
        starts = [r for r in train if r["obs"]["signal"] == "init"]
        if (not all(r["origin"][-1] == "forward" for r in starts)
                or len({tuple(r["origin"]) for r in starts}) != len(starts)):
            raise ValueError("missing or ambiguous rolling-origin B startup")
        if not 0 < args.forward_init <= len(starts) or args.forward_init >= args.b_draws:
            raise ValueError("invalid B startup draw count")
        rest = [r for r in train if r["obs"]["signal"] != "init"]
        draws = quota(starts, args.forward_init) + quota(rest, args.b_draws-args.forward_init)
    else:
        draws = quota(train, args.b_draws)
    # Preserve the order of all A/C rows, including their positions when using 69 B examples.
    selected, remaining = [], iter(draws)
    for r in prior:
        if r["task"] == "B":
            if r["split"] == "train":
                replacement = next(remaining, None)
                if replacement:
                    selected.append(replacement)
        else:
            validate(selector, r)
            selected.append(r)
    selected.extend(remaining)
    selected.extend(dev)
    if len({r["id"] for r in selected}) != len(selected):
        raise ValueError("repeated example ID")
    counts = Counter("-".join([r["split"], r["task"], r["obs"]["signal"], r["label"]])
                     for r in selected)
    traces = dict(prior=source["sha256"], source_b=digest(args.bpanel), oracle=digest(args.oracle),
                  b_draws=args.b_draws, forward_init=args.forward_init, min_spread=args.min_spread,
                  b_ids=[r["id"] for r in draws])
    meta, trace = payload(selected), payload(traces)
    audit = dict(policy="lora_ver31", archive=archive, sha256=sha256(meta).hexdigest(),
                 data=source["data"], trace_sha256=sha256(trace).hexdigest(), counts=counts)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"meta.json").write_bytes(meta)
    (args.output/"traces.json").write_bytes(trace)
    (args.output/"audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps(dict(counts=counts, distinct_b=len({r["prompt"] for r in draws}),
                          train=sum(r["split"] == "train" for r in selected),
                          dev=sum(r["split"] == "dev" for r in selected))))


if __name__ == "__main__":
    os.umask(0o077)
    cli = ArgumentParser(description=__doc__)
    for key in ("prior", "bpanel", "oracle", "output"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--b-draws", type=int, default=0, help="0 for all B training rows in original order")
    cli.add_argument("--forward-init", type=int, default=0, help="reserve B startup draws from continuous validation")
    cli.add_argument("--min-spread", type=float, help="minimum relative risk spread among B update candidates")
    args = cli.parse_args()
    if args.b_draws < 0:
        cli.error("negative B count")
    if args.min_spread is not None and not 0 <= args.min_spread < 1:
        cli.error("invalid relative risk spread")
    build(args)
