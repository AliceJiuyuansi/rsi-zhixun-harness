"""Generate a small train-only, paired candidate panel using the deployed menus."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from copy import deepcopy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from baselines.data import read_dataset
from baselines.model import Model
import choices
import decision
import evidence
import residual
import selector
import task_a
import task_c


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def split_data(k, data, fold):
    y = data["y"]
    idx = np.arange(len(y))
    if k == "A":
        blocks = np.split(idx, np.flatnonzero(np.diff(y) != 0) + 1)
        by_class = [[b for b in blocks if y[b[0]] == c] for c in np.unique(y)]
        assert all(len(g) >= 2 for g in by_class)
        hold = np.concatenate([g[fold % len(g)] for g in by_class])
        fit = np.setdiff1d(idx, hold)
    elif k == "B":
        assert not np.any(np.diff(y) > 0)
        cut = int(len(idx) * (0.68 + 0.05 * (fold % 4)))
        fit, hold = idx[:cut-32], idx[cut:]
    else:
        groups = np.split(idx, np.flatnonzero(np.diff(y) > 0) + 1)
        assert len(groups) >= 2 and all(y[g[-1]] == 0 for g in groups)
        hold = groups[fold % len(groups)]
        fit = np.setdiff1d(idx, hold)
    assert len(fit) and len(hold) and not np.intersect1d(fit, hold).size

    def subset(indices):
        return dict(x=data["x"][indices], y=y[indices], paths=data["paths"],
                    ids=[data["ids"][i] for i in indices],
                    sha256=sha(data["sha256"].encode()+indices.tobytes()))
    return evidence.TrainingSplit(subset(fit)), subset(hold)


def initial(k, cfg, t, seed):
    x, y = t["x"], t["y"]
    m = Model(cfg["task"], t["paths"], cfg["classes"], x, y, hidden=cfg["hidden"],
              seed=seed, batch_size=cfg["batch_size"], learning_rate=cfg["learning_rate"])
    m.meta["profile"] = k
    if k == "B":
        m.meta["target_unit"] = "minutes"
    if cfg.get("balance_classes"):
        n = np.bincount(y)
        reps = np.rint(n.max() / np.maximum(n, 1)).astype(int).clip(1, 4)
        ids = np.concatenate([np.arange(len(y))] + [
            np.tile(np.flatnonzero(y == i), c - 1) for i, c in enumerate(reps) if c > 1])
        x, y = x[ids], y[ids]
    m.fit(x, y, cfg["epochs"])
    return m


def panel(k, cfg, data, fold, seed, split):
    t, v = split_data(k, data, fold)
    m = initial(k, cfg, t, seed)
    metric = residual.metric(m)
    history = []
    for i in range(1, 9):
        parent = sha(b"".join(a.tobytes() for a in m.params.values()))
        before = evidence.score(m, v)[metric]
        stalls = 0
        for previous in reversed(history):
            if previous["accepted"]:
                break
            stalls += 1
        opts = choices.menu(m, len(t["y"]), stalls)
        obs = selector.state(m, t, v, history, i, stalls, opts)
        if k == "A":
            opts, obs = task_a.configure(m, t, opts, obs)
        elif k == "B":
            obs = selector.narrow(obs)
        else:
            opts, obs = task_c.configure(m, t, opts, obs, history, parent)
        msg = selector.messages(obs)
        gains = {a: [] for a in obs["choices"]}
        first = {}
        for alt in (seed, seed + 50000):
            same = deepcopy(m)
            same.meta["seed"] = alt
            for a in obs["choices"]:
                if opts[a] is None:
                    gains[a].append(0.0)
                    continue
                fit = task_c.trial if k == "C" else residual.trial
                child, res = fit(same, t, v, opts[a], lambda: False)
                g = residual.gain(metric, res["value"], before)
                gains[a].append(g)
                if alt == seed:
                    first[a] = child, res
        robust = {a: min(g) for a, g in gains.items()}
        default = obs.get("c_policy", {}).get("default", "A0")
        label = max(robust, key=robust.get)
        if robust[label] <= 0 and "A8" in gains:
            label = "A8"
        elif robust[label] <= robust[default] + 0.001 and robust[default] > 0:
            label = default
        yield dict(id=f"{k}-{seed}-{i}", task=k, split=split, fold=fold, parent=parent,
                   seed=seed, paired_seed=seed+50000, round=i, fit_n=len(t["y"]), hold_n=len(v["y"]),
                   obs=obs, label=label, rewards=gains, prompt=sha(selector.dump(msg).encode()))
        if label == "A8":
            break
        child, result = first[label]
        g = gains[label][0]
        adopted = g > 0
        history.append(selector.small(dict(round=i, parent=parent, choice=label, accepted=adopted,
                     outcome="adopt" if adopted else "hold", metric=result["value"] if adopted else before,
                     steps=result["steps"], dynamics=result.get("dynamics"), updates=result.get("updates", {}),
                     gain_vs_parent=g, bias=evidence.score(child, v).get("bias"))))
        if adopted:
            m = child


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    args.dest.mkdir(parents=True, exist_ok=False)
    info = dict(source="v4 public/train.jsonl only", files={}, counts={}, policy=decision.VERSION)
    rows, seen, parents = [], set(), {}
    for k in "ABC":
        config = json.loads((ROOT / "src/baselines/configs" / (k+".json")).read_text())
        data = read_dataset(args.data / k / "public/train.jsonl", config["task"], config["classes"])
        info["files"][k] = data["sha256"]
        for fold in range(6):
            split = "train" if fold < 5 else "dev"
            for item in panel(k, config, data, fold, 413+37*fold, split):
                assert parents.setdefault(item["parent"], split) == split
                if item["prompt"] in seen:
                    continue
                seen.add(item["prompt"])
                rows.append(item)
        print(k, len(rows), flush=True)
    for split in ("train", "dev"):
        part = [r for r in rows if r["split"] == split]
        info["counts"][split] = dict(Counter(r["task"]+"-"+r["label"] for r in part))
    body = selector.dump(rows).encode()
    (args.dest / "meta.json").write_bytes(body)
    info["sha256"] = sha(body)
    (args.dest / "audit.json").write_text(json.dumps(info, indent=2)+"\n")
    print(info["counts"])
