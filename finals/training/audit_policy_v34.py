"""Audit v34 SFT and dev using the PyTRiO Python environment, offline by default.

Pass PANEL RUN TOKENIZER. Compressed panels also need --source-panel pointing
to the original panel. Use --ab-reference path/to/ver32/sampler.jsonl for
the original A/B choices. --partial verifies a prefix while training runs.
--execute-pairs makes two *new* paid calls per pair. Pair selection is blind
to labels and predictions. Changed choices test response to the whole state
bundle, not the causal effect of any one field. Dev is a single engine.
"""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random

import numpy as np

from context_v21 import packaged_selector
import sampler as s


def require(ok, why):
    if not ok:
        raise ValueError(why)


def lines(path):
    if not path.exists():
        return []
    return list(map(json.loads, path.read_text().splitlines()))


def fingerprint(messages):
    return sha256(s.s.dump(messages).encode()).hexdigest()


def names(row):
    obs = row["obs"]
    return {k: s.s.names(obs)[k] for k in obs["choices"]}


def decision(row, raw):
    obs = row["obs"]
    legal = {name: k for k, name in names(row).items()}
    response, error = (s.s.parse_method if obs.get("word") else s.s.parse)(raw, legal)
    if not error:
        return legal[response], None
    fallback = "A8" if "A8" in obs["choices"] else next(iter(obs["choices"]))
    if row["task"] == "C" and obs.get("robust") and "A7" in obs["choices"]:
        fallback = "A7"
    return fallback, error


def prepare(args):
    s.s, archive = packaged_selector(34)
    s.audit = s.read(args.panel/"audit.json")
    cfg = s.read(args.run/"config.json")
    require(cfg["policy"] == s.audit["policy"] == "lora_ver34"
            and cfg["archive"] == s.audit["archive"] == archive
            and cfg["source"] == s.audit["sha256"] == s.digest(args.panel/"meta.json"),
            "panel, training or archive mismatch")
    require(cfg["tokenizer"] == s.digest(args.tokenizer/"tokenizer.json")
            and cfg["template"] == s.digest(args.tokenizer/"tokenizer_config.json"),
            "template/tokenizer changed")
    s.tok = s.Tokenizer.from_file(str(args.tokenizer/"tokenizer.json"))
    s.template = s.SandboxedEnvironment().from_string(s.read(args.tokenizer/"tokenizer_config.json")["chat_template"])
    rows = s.read(args.panel/"meta.json")
    train = [r for r in rows if r["split"] == "train"]
    dev = [r for r in rows if r["split"] == "dev"]
    require(len({r["id"] for r in rows}) == len(train)+len(dev) == len(rows)
            and not set(r["prompt"] for r in train).intersection(r["prompt"] for r in dev)
            and [r["id"] for r in train] == cfg["ids"], "unpaired or overlapping splits")
    for r in dev:
        require(fingerprint(s.s.transfer_messages(r["obs"])) == r["prompt"]
                and r["label"] in r["obs"]["choices"], "invalid dev prompt")
    source = args.source_panel or args.panel
    require(s.digest(source/"meta.json") == s.audit.get("source", s.audit["sha256"])
            and [r for r in s.read(source/"meta.json") if r["split"] == "dev"] == dev,
            "incorrect source panel")
    traces = {r["id"]: r for r in s.read(source/"trajectory.json")}
    for row in dev:
        if row["task"] != "C":
            continue
        key = row["id"].removesuffix("-retry").removesuffix("-init")
        t = traces[key]
        row["rejected"] = set(t.get("rejected", []))
        if "accepted" in t:
            row["rejected"] = set(row["effective"])-set(t["accepted"])-{"A8"}
        require(set(row["obs"].get("failed", [])) <= row["rejected"]
                and set(row["effective"]) == set(row["obs"]["choices"]), "bad retry menu")
        for a, loss in row["effective"].items():
            if "cold" in t:
                mse = t["cold"][a]
            else:
                curve = np.array(t["mse"][a])
                mse = .85*np.average(curve, weights=.37**np.arange(len(curve)))+.15*curve.max()
            require(math.isclose(math.sqrt(mse), loss, abs_tol=1.e-9)
                    and (a not in row["rejected"] or loss == row["before"]),
                    "recorded and reconstructed risk differ")
        require(math.isclose(row["effective"][row["label"]], min(row["effective"].values()),
                             abs_tol=1.e-8), "incorrect oracle label")
    return cfg, train, dev


def verify_training(args, cfg, train):
    uid = s.read(args.run/"run.json")["run"]
    steps = lines(args.run/"train.jsonl")
    # Re-create the exact supervision masks, including synthetic brief variants.
    cache, size = {}, {}
    for row in train:
        key = row["prompt"], row["label"]
        if key not in cache:
            _, n, tokens = s.datum(row)
            cache[key] = (n, tokens)
        size[row["id"]] = cache[key]
    require(sum(n for n, _ in size.values()) == cfg["input_tokens"]
            and sum(t for _, t in size.values()) == cfg["supervised"], "tokenizer accounting")
    index, losses = 0, []
    total = cfg["epochs"]*math.ceil(len(train)/cfg["batch"])
    require(len(steps) <= total and (args.partial or len(steps) == total), "incomplete or extra steps")
    for epoch in range(cfg["epochs"]):
        order = cfg["ids"].copy()
        random.Random(cfg["seed"]+epoch).shuffle(order)
        n, loss_sum = 0, 0.
        for offset in range(0, len(order), cfg["batch"]):
            if index == len(steps):
                break
            step = steps[index]
            index += 1
            ids = order[offset:offset+cfg["batch"]]
            tokens = sum(size[k][1] for k in ids)
            m, opt = step["metrics"], step["optim"]["metrics"]
            require(step["run"] == uid and (step["epoch"], step["offset"]) == (epoch, offset)
                    and step["ids"] == ids and tokens == step["supervised"] == m["token_count"]
                    and math.isclose(m["loss_sum"], tokens*m["loss_mean"], rel_tol=1.e-5, abs_tol=1.e-6)
                    and math.isfinite(opt["grad_norm"]) and math.isclose(opt["learning_rate"], cfg["lr"]),
                    f"invalid training step {index}")
            n += tokens
            loss_sum += m["loss_sum"]
        if n:
            losses.append(dict(tokens=n, loss=loss_sum/n, complete=n == cfg["supervised"]))
    report = dict(steps=index, expected=total, rank=cfg["rank"], batch=cfg["batch"],
                  samples=len(train), tokens_per_epoch=cfg["supervised"], epochs=losses)
    if args.partial and not (args.run/"weights.json").exists():
        return report, None
    saved, weights = (s.read(args.run/name) for name in ("saved.json", "weights.json"))
    uri = weights["uri"]
    require(uid == weights["run"] == saved["run"] and uri == saved["uri"]
            and uri.startswith(f"trio://{uid}/sampler_weights/")
            and sum(r["path"] == uri and r["checkpoint_type"] == "sampler"
                    for r in weights["checkpoints"]["checkpoints"]) == 1,
            "persistent sampler mismatch")
    return report, uri


def evaluate(rows, choices):
    """Mean per-state horizon risk, not official RMSE or free-running policy value."""
    risk = [r["effective"][k] for r, k in zip(rows, choices, strict=True)]
    base = np.array([r["before"] for r in rows])
    best = np.array([min(r["effective"].values()) for r in rows])
    regret = np.array(risk)-best
    return dict(n=len(rows), risk=float(np.mean(risk)), regret=float(np.mean(regret)),
                relative_regret=float(np.mean(np.minimum(regret/np.maximum(1., best), 2.))),
                wins=int(np.sum(np.array(risk) < base-1.e-8)), ties=int(np.sum(regret < 1.e-8)),
                worse_than_hold=int(np.sum(np.array(risk) > base+1.e-8)), hold=choices.count("A8"),
                rejected=sum(k in r["rejected"] for r, k in zip(rows, choices, strict=True)))


def risk_report(rows, calls):
    if not rows:
        return None
    actions = [calls[r["id"]]["choice"] for r in rows]
    names_by_key = {}
    for row in rows:
        names_by_key.update(names(row))
    fixed, by_action = {}, {}
    for key, word in names_by_key.items():
        # No unsupported choice is scored as if it were on the menu.
        available = [r for r in rows if key in r["effective"]]
        assigned = [r for r, k in zip(rows, actions, strict=True) if k == key]
        fixed[word] = dict(available=len(available),
                           on_available=evaluate(available, [key]*len(available)),
                           else_hold=evaluate(rows, [key if key in r["effective"] else "A8" for r in rows]))
        if assigned:
            by_action[word] = evaluate(assigned, [key]*len(assigned))
    return dict(policy=evaluate(rows, actions), oracle=evaluate(rows, [r["label"] for r in rows]),
                actions=by_action, fixed=fixed)


def dev_report(args, dev, uri):
    log = lines(args.run/"sampler.jsonl")
    calls = {r["id"]: r for r in log}
    require(len(log) == len(calls) and set(calls) <= {r["id"] for r in dev}
            and (args.partial or len(log) == len(dev)), "incomplete or duplicated dev calls")
    for row in dev:
        if row["id"] not in calls:
            continue
        c = calls[row["id"]]
        require(uri and c["model"] == uri and c["sampling_run"] and not c.get("replayed")
                and c["prompt"] == row["prompt"] and c["target"] == row["label"]
                and c["task"] == row["task"] and c["input"] > 0
                and (c["choice"], c["fallback"]) == decision(row, c["raw"]), "invalid dev receipt")
    result = dict(n=len(log), expected=len(dev), tokens=sum(c["input"]+c["output"] for c in log),
                  fallback=sum(bool(c["fallback"]) for c in log))
    original = {}
    if args.ab_reference:
        original = {r["id"]: r for r in lines(args.ab_reference) if r["task"] in ("A", "B")}
        require(original and all(original[r["id"]]["prompt"] == r["prompt"]
                                 for r in dev if r["task"] in ("A", "B")), "wrong AB reference")
    for task in "ABC":
        rows = [r for r in dev if r["task"] == task and r["id"] in calls]
        actual = [calls[r["id"]]["choice"] for r in rows]
        result[task] = dict(n=len(rows), choices=Counter(actual),
                            label_hits=sum(calls[r["id"]]["choice"] == r["label"] for r in rows))
        if task != "C":
            if original:
                result[task]["unchanged"] = sum(original[r["id"]]["choice"] == calls[r["id"]]["choice"]
                                                for r in rows)
            continue
        init = [r for r in rows if r["obs"]["signal"] == "init"]
        updates = [r for r in rows if r["obs"]["signal"] == "update"]
        for name, group in (("init", init), ("updates", updates),
                            ("first_attempt", [r for r in updates if not r["obs"].get("failed")]),
                            ("retry", [r for r in updates if r["obs"].get("failed")])):
            result["C"][name] = risk_report(group, calls)
    return result, calls


def matched(dev, count):
    # Preselect disjoint pairs using only already visible fields. No label,
    # model response, validation outcome or future loss is used for selection.
    groups = defaultdict(list)
    for row in dev:
        o = row["obs"]
        if row["task"] != "C" or o["signal"] != "update" or o.get("failed"):
            continue
        c = o["control"]
        signature = (c["model"], c["prior"], tuple(c), s.s.dump(o["choices"]))
        groups[signature].append(row)
    rng = random.Random(340034)
    pairs = []
    for rows in groups.values():
        rng.shuffle(rows)
        while len(rows) > 1:
            a = rows.pop()
            i = min(range(len(rows)), key=lambda j: sum(abs(x-y) for x, y in zip(
                a["obs"]["control"]["state"][:2], rows[j]["obs"]["control"]["state"][:2])))
            b = rows.pop(i)
            swapped = deepcopy(a["obs"])
            swapped["control"] = deepcopy(b["obs"]["control"])
            m = s.s.transfer_messages(swapped)
            require(m == s.s.transfer_messages(b["obs"]) and a["prompt"] != b["prompt"],
                    "matched prompt has other changes")
            pairs.append((a, b))
    rng.shuffle(pairs)
    require(len(pairs) >= count, f"only {len(pairs)} disjoint pairs available")
    return pairs[:count]


def probe(args, pairs, uri, calls):
    output = args.pair_log
    result = dict(planned=len(pairs), expected_calls=2*len(pairs),
                  comparison="whole control bundle within parent model/prior and ordered menu")
    if not output:
        return result
    rows = [r for pair in pairs for r in pair]
    saved = lines(output)
    if args.execute_pairs:
        require(not output.exists(), "choose a fresh pair log, no paid replay")
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x") as file:
            client = s.trio.ServiceClient().create_sampling_client(s.MODEL, model_path=uri)

            def infer(row):
                _, ids = s.prompt(row)
                res = client.sample(s.trio.ModelInput.from_ints(ids), sampling_params=s.trio.SamplingParams(
                    max_tokens=10, temperature=0, top_p=1, stop=["<|im_end|>", "<|endoftext|>"])).result(timeout=900)
                seq, = res.sequences
                raw = seq.text if seq.text is not None else s.tok.decode(seq.tokens)
                return dict(id=row["id"], prompt=row["prompt"], model=uri, raw=raw,
                            sampling_run=client.sampling_run_cuid, input=res.input_tokens,
                            output=res.output_tokens)

            with ThreadPoolExecutor(3) as pool:
                for response in pool.map(infer, rows):
                    print(s.s.dump(response), file=file, flush=True)
                    saved.append(response)
    sessions = {c["sampling_run"] for c in saved}
    require(len(saved) == len(rows) and len(sessions) == 1 and all(sessions)
            and sessions.isdisjoint({c["sampling_run"] for c in calls.values()}),
            "paired calls need an independent sampler session")
    outcomes = []
    for r, c in zip(rows, saved, strict=True):
        require(c["id"] == r["id"] and c["prompt"] == r["prompt"] and c["model"] == uri
                and c["input"] > 0 and not c.get("replayed"), "unpaired model response")
        action, err = decision(r, c["raw"])
        outcomes.append(None if err else names(r)[action])
    valid = [(x, y) for x, y in zip(outcomes[::2], outcomes[1::2]) if x and y]
    result.update(valid=len(valid), changed=sum(x != y for x, y in valid),
                  transitions=Counter(f"{x} -> {y}" for x, y in valid),
                  fallback=sum(v is None for v in outcomes),
                  repeated_dev_actions=sum(names(r)[calls[r["id"]]["choice"]] == action
                                           for r, action in zip(rows, outcomes, strict=True)))
    return result


def main(args):
    cfg, train, dev = prepare(args)
    pairs = matched(dev, args.pairs)
    train_report, uri = verify_training(args, cfg, train)
    dev_result, calls = dev_report(args, dev, uri)
    result = dict(archive=cfg["archive"], source=cfg["source"], training=train_report, dev=dev_result,
                  pairs=probe(args, pairs, uri, calls))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))


if __name__ == "__main__":
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for name in ("panel", "run", "tokenizer"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--source-panel", type=Path)
    parser.add_argument("--ab-reference", type=Path)
    parser.add_argument("--partial", action="store_true", help="allow incomplete training/dev logs")
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument("--pair-log", type=Path, help="private paired sampling receipts")
    parser.add_argument("--execute-pairs", action="store_true", help="two paid calls per pair")
    args = parser.parse_args()
    if args.partial and args.pair_log or args.execute_pairs and not args.pair_log or args.pairs < 1:
        parser.error("pair logs require full training and dev, paid probes require --pair-log")
    main(args)
