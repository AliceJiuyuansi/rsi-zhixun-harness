"""C trajectory supervision on public training devices, plus frozen T01 prompts.

Only the first four training flights enter the observer. The next five
training flights are held out and used only for expert loss. No validation
or official evaluation target enters the student labels. Score all experts
prior to the validation gate. Pool local risks to reduce single-window noise.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np

import bench_oracle_v48 as panel
from bench_disjoint_v49 import plans
import atlas_v52 as atlas
import selector

ROOT = Path(__file__).resolve().parents[1]
SCHEDULES = [("next", 7136481, 5), ("ordered", 7361817, 4), ("independent", 2861763, 5)]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def score(curves, noise, typical, x, y, query, labels):
    ctx = atlas.evidence(curves, x, y, noise, typical)
    model = atlas.fit(curves, x, y, noise)
    pred = np.stack([atlas.estimate(model, query, m) for m in atlas.MODES.values()])
    return ctx, ((pred-labels)**2).mean(1).tolist()


def collect(args):
    data, device, mode, start, count = args

    def schedule(n, d, seeds):
        for seed in seeds:
            t, q = plans(n, d, seed, mode)
            yield str(seed), np.r_[t[0], q[1]]

    def evaluate(model, arrays, key, ids, position):
        tp, sp, y, _, _ = arrays
        seen = np.delete(ids[:5], position)
        hold = ids[5:10]
        assert len(set(ids[:10])) == 10
        h = model.meta["signal_v5"]
        return score(np.asarray(h["atlas52"]), max(.001, h["noise"]), h["typical"],
                     tp[seen], y[seen], sp[hold], y[hold])

    fn = panel.bench.plans if mode == "next" else schedule
    with patch.object(panel, "evaluate", evaluate), patch.object(panel.bench, "plans", fn):
        return device, panel.run_one((data, device, start, count))


def encode(ctx):
    return [ctx[k] for k in ("level", "step", "uneven", "wear", "response")]+ctx["prefix"]


def targets(records):
    pooled = defaultdict(list)
    for ctx, loss in records:
        pooled[selector.dump(ctx)].append(loss)
    keys = sorted(pooled)
    x = np.array([encode(json.loads(k)) for k in keys], dtype=float)
    x /= np.maximum(x.std(0), 1.)
    risk = np.array([np.mean(pooled[k], axis=0) for k in keys])
    for j, key in enumerate(keys):
        order = np.argsort(np.sum((x-x[j])**2, axis=1), kind="stable")
        # Shrink toward nearby releases and break close ties with the
        # joint observer, which marginalizes both arrival processes.
        loss = .3*risk[j]+.7*risk[order[:32]].mean(0)
        index = int(np.argmin(loss+[0., .25, .25]))
        yield json.loads(key), list(atlas.MODES)[index]


def build(previous, output, groups):
    # Keep prior controls for larger or deferred arrivals too.
    rows = json.loads(previous.read_bytes())
    seen = {r["prompt"] for r in rows}
    counts = {}
    for split, devices, cap in [("train", (0, 1, 2), 360), ("dev", (3,), 48)]:
        records = [v for d, group in groups if d in devices for v in group]
        choices = list(targets(records))
        order = np.random.default_rng(5252).permutation(len(choices))
        labels = Counter()
        for j in order:
            ctx, label = choices[j]
            obs = atlas.observation(ctx)
            msg = selector.dump(selector.transfer_messages(obs))
            key = sha256(msg.encode()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            rows.append(dict(task="C", obs=obs, label=label, prompt=key, split=split,
                             id="atlas-"+key[:16]))
            labels[label] += 1
            if sum(labels.values()) == cap:
                break
        counts[split] = dict(windows=len(records), distinct=len(choices), labels=dict(labels))
    output.mkdir()
    meta = output/"meta.json"
    meta.write_text(json.dumps(rows, ensure_ascii=False, separators=(",", ":"))+"\n")
    audit = dict(policy="lora_ver52", archive=digest(ROOT/"dist/lora_ver52.zip"),
                 sha256=digest(meta), previous=digest(previous), trajectory=counts)
    (output/"audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    print(json.dumps(audit))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for arg in ("data", "previous", "output"):
        cli.add_argument(arg, type=Path)
    args = cli.parse_args()
    with ProcessPoolExecutor(6) as pool:
        groups = list(pool.map(collect, [(args.data, d, *s) for s in SCHEDULES for d in range(4)]))
    build(args.previous, args.output, groups)
