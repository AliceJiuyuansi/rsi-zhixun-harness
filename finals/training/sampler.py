"""Opt-in PyTRiO SFT and matched-seed prompt evaluation. No contest credentials in source."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time

from jinja2.sandbox import SandboxedEnvironment
from tokenizers import Tokenizer
import pytrio as trio

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import selector as s

MODEL = "Qwen/Qwen3.5-4B"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def save(path, obj):
    with path.open("x") as f:
        f.write(s.dump(obj) + "\n")


def append(path, obj):
    with path.open("a") as f:
        f.write(s.dump(obj) + "\n")
        f.flush()
        os.fsync(f.fileno())


def prompt(row):
    msgs = s.transfer_messages(row["obs"]) if "signal" in row["obs"] else s.messages(row["obs"])
    assert sha256(s.dump(msgs).encode()).hexdigest() == row["prompt"]
    assert row["label"] in row["obs"]["choices"]
    if (audit["policy"] in ("lora_ver24", "lora_ver25", "lora_ver29", "lora_ver30", "lora_ver31", "lora_ver32", "lora_ver34", "lora_ver35", "lora_ver36", "lora_ver37", "lora_ver38", "lora_ver39", "lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52") and row["task"] == "C" and row["split"] == "train"
            and int(row["prompt"][:4], 16) % 4 == 0):
        # Vary the surrounding instructions without modifying the actual menu.
        from context_v21 import contextual
        msgs = contextual(msgs)
    text = template.render(messages=msgs, add_generation_prompt=True, enable_thinking=False)
    return text, tok.encode(text, add_special_tokens=False).ids


def datum(row):
    text, pre = prompt(row)
    label = row["label"]
    if audit["policy"] in ("lora_ver10", "lora_ver14", "lora_ver16", "lora_ver17", "lora_ver18", "lora_ver19", "lora_ver20", "lora_ver24", "lora_ver25", "lora_ver29", "lora_ver30", "lora_ver31", "lora_ver32", "lora_ver34", "lora_ver35", "lora_ver36", "lora_ver37", "lora_ver38", "lora_ver39", "lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52"):
        label = s.names(row["obs"])[label]
    answer = label if row["obs"].get("word") else s.dump(dict(choice=label))
    full = text + answer + "<|im_end|>"
    ids = tok.encode(full, add_special_tokens=False).ids
    if ids[:len(pre)] != pre or len(ids) > 2048:
        raise ValueError("unexpected template")
    weights = [0.0]*(len(pre)-1) + [1.0]*(len(ids)-len(pre))
    return trio.Datum(model_input=trio.ModelInput.from_ints(ids[:-1]),
                      loss_fn_inputs={"target_tokens": ids[1:], "weights": weights}), len(weights), int(sum(weights))


def train():
    subset = [r for r in rows if r["split"] == "train"]
    data = [datum(row) for row in subset]
    cohort = audit["policy"] == "lora_ver10"
    transfer = audit["policy"] == "lora_ver6"
    cfg = dict(model=MODEL, rank=16, seed=417, lr=0.0001, epochs=2 if transfer else 3, batch=16 if transfer else 8,
               task="C" if cohort else ("BC" if transfer else "all"), ids=[r["id"] for r in subset], source=audit["sha256"],
               tokenizer=digest(args.tokenizer/"tokenizer.json"), template=digest(args.tokenizer/"tokenizer_config.json"),
               input_tokens=sum(x[1] for x in data), supervised=sum(x[2] for x in data),
               policy=audit["policy"], archive=digest(ROOT/"dist"/(audit["policy"]+".zip")))
    if audit["policy"] in ("lora_ver14", "lora_ver16", "lora_ver17", "lora_ver18", "lora_ver19", "lora_ver20", "lora_ver24", "lora_ver25", "lora_ver29", "lora_ver30", "lora_ver31", "lora_ver32", "lora_ver34", "lora_ver35", "lora_ver36", "lora_ver37", "lora_ver38", "lora_ver39", "lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52"):
        if cfg["archive"] != audit["archive"]:
            raise ValueError("panel ZIP changed")
        cfg.update(rank=args.rank, lr=args.lr, epochs=args.epochs, batch=args.batch, seed=args.seed,
                   task="ABC", balance="deduplicated states by task, status and legal method")
        if audit["policy"] in ("lora_ver38", "lora_ver39", "lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52"):
            cfg["balance"] = "R7 AB frozen draws, C fleet risk then conditional first release and continuation"
        if audit["policy"] == "lora_ver52":
            cfg["balance"] = "T01 outside C handoff, pooled held-flight risk on source fleets"
        if audit["policy"] == "lora_ver37":
            cfg["balance"] = "AB prototypes, C held target with three other sources, separate development targets"
        if audit["policy"] == "lora_ver36":
            cfg["balance"] = "verified AB, C same-parent accepted forecast cost by release, device-disjoint development"
        if audit["policy"] == "lora_ver35":
            cfg["balance"] = ("B track replay, C state-specific paired regret and regime support"
                              if audit.get("source") else "B track replay, C paired regret with uncertain releases shrunk to carry")
        if audit["policy"] == "lora_ver34":
            cfg["balance"] = "verified AB replay plus C whole-engine paired risk and retry feedback"
        if audit["policy"] == "lora_ver32":
            cfg["balance"] = "unchanged v31 A/B examples, cross-fitted C choices from paired candidate risk"
        if audit["policy"] == "lora_ver31":
            cfg["balance"] = "unchanged v30 A/C examples; B draws recorded in the panel trace"
        limit = {"lora_ver34": 256, "lora_ver52": 128}.get(audit["policy"], 64)
        if not (1 <= args.epochs <= 10 and 0 < args.lr <= .001 and 1 <= args.batch <= limit):
            raise ValueError("invalid training schedule")
    if cohort:
        if cfg["archive"] != audit["archive"]:
            raise ValueError("panel ZIP changed")
        cfg.update(balance="equal counts by effective winner", lr=.00005)
    print(len(data), cfg["input_tokens"], cfg["supervised"], flush=True)
    if not args.execute:
        return
    run.mkdir(parents=True, exist_ok=False)
    save(run/"config.json", cfg)
    service = trio.ServiceClient()
    client = service.create_lora_training_client(MODEL, rank=cfg["rank"], seed=cfg["seed"])
    uid = client.training_run_cuid
    save(run/"run.json", dict(run=uid))
    for epoch in range(cfg["epochs"]):
        order = list(range(len(data)))
        rng = random.Random(cfg["seed"]+epoch)
        if cohort:
            groups = [[i for i, r in enumerate(subset) if r["label"] == key] for key in ("A0", "A7")]
            size = min(map(len, groups))
            if not size:
                raise ValueError("both actions required")
            order = [i for group in groups for i in rng.sample(group, size)]
        rng.shuffle(order)
        for offset in range(0, len(order), cfg["batch"]):
            idx = order[offset:offset+cfg["batch"]]
            batch = [data[i] for i in idx]
            if sum(d[1] for d in batch) > 196608:
                raise ValueError("training token limit exceeded")
            fb = client.forward_backward([d[0] for d in batch], "cross_entropy", auto_shift=False).result(timeout=args.step_timeout)
            supervised = sum(d[2] for d in batch)
            if fb.metrics.get("token_count") != supervised or not math.isfinite(fb.metrics["loss_mean"]):
                raise ValueError("supervision check failed")
            opt = client.optim_step(trio.AdamParams(learning_rate=cfg["lr"])).result(timeout=args.step_timeout)
            append(run/"train.jsonl", dict(epoch=epoch, offset=offset, run=uid, metrics=fb.metrics,
                   ids=[subset[i]["id"] for i in idx], supervised=supervised, optim=opt.model_dump(mode="json")))
            print(epoch+1, offset, fb.metrics["loss_mean"], flush=True)
    path = client.save_weights_for_sampler(args.name).result(timeout=900).path
    save(run/"saved.json", dict(uri=path, run=uid))
    ck = service.create_rest_client().list_checkpoints(uid).result(timeout=60).model_dump(mode="json")
    if not any(x["path"] == path and x["checkpoint_type"] == "sampler" for x in ck["checkpoints"]):
        raise ValueError("saved URI not confirmed")
    save(run/"weights.json", dict(uri=path, run=uid, checkpoints=ck))
    print("verified sampler", args.name, flush=True)


def compare():
    dev = [r for r in rows if r["split"] == "dev"]
    if args.spot36:
        if args.only != "sampler" or args.reference or audit["policy"] not in ("lora_ver36", "lora_ver37", "lora_ver38", "lora_ver39", "lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52"):
            raise ValueError("spot36 only supports v36-v39 samplers")
        from spot_v36 import sample
        dev = sample(dev)
    cfg = read(run/"config.json")
    if cfg["source"] != audit["sha256"] or cfg["archive"] != digest(ROOT/"dist"/(audit["policy"]+".zip")):
        raise ValueError("paired evaluation must match the training panel and ZIP")
    assert not set(cfg["ids"]).intersection(r["id"] for r in dev)
    if not args.execute:
        return
    service = trio.ServiceClient()
    models = [] if args.only == "sampler" else [("base", None)]
    if args.only != "base":
        models.append(("sampler", read(run/"weights.json")["uri"]))
    if args.reference:
        models.append(("reference", read(args.reference)["uri"]))
    for name, path in models:
        # Independent jobs may start the base control before SFT finishes.
        # Serialize writes and re-check prior receipts after acquiring the lock.
        import fcntl
        lock = (run/(name+".lock")).open("a")
        fcntl.flock(lock, fcntl.LOCK_EX)
        out = run/(name+("-spot.jsonl" if args.spot36 else ".jsonl"))
        prior = {r["id"]:r["prompt"] for r in map(json.loads,out.read_text().splitlines())} if out.exists() else {}
        if any(r["id"] in prior and prior[r["id"]] != r["prompt"] for r in dev):
            raise ValueError("conflicting saved prompt")
        if all(prior.get(r["id"]) == r["prompt"] for r in dev):
            continue
        client = service.create_sampling_client(MODEL, model_path=path)
        def infer(row):
            _, ids = prompt(row)
            start = time.monotonic()
            result = client.sample(trio.ModelInput.from_ints(ids), sampling_params=trio.SamplingParams(
                max_tokens=2 if audit["policy"] in ("lora_ver36", "lora_ver37", "lora_ver38", "lora_ver39", "lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52") and row["obs"]["signal"] == "hold" else 10 if (audit["policy"] in ("lora_ver29", "lora_ver30", "lora_ver31", "lora_ver32", "lora_ver34", "lora_ver35", "lora_ver36", "lora_ver37", "lora_ver38", "lora_ver39", "lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52") and (row["task"] == "C" or
                     (row["task"] == "B" and row["obs"].get("failed")))) else 40, temperature=0, top_p=1, stop=["<|im_end|>", "<|endoftext|>"])).result(timeout=900)
            seq, = result.sequences
            raw = seq.text if seq.text is not None else tok.decode(seq.tokens)
            allowed = {k: k for k in row["obs"]["choices"]}
            if audit["policy"] in ("lora_ver10", "lora_ver14", "lora_ver16", "lora_ver17", "lora_ver18", "lora_ver19", "lora_ver20", "lora_ver24", "lora_ver25", "lora_ver29", "lora_ver30", "lora_ver31", "lora_ver32", "lora_ver34", "lora_ver35", "lora_ver36", "lora_ver37", "lora_ver38", "lora_ver39", "lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52"):
                names = s.names(row["obs"])
                allowed = {names[k]: k for k in allowed}
            label, error = (s.parse_method if row["obs"].get("word") else s.parse)(raw, allowed)
            choice = allowed.get(label, "A0")
            if error and "signal" in row["obs"]:
                if audit["policy"] in ("lora_ver16", "lora_ver17", "lora_ver18", "lora_ver19", "lora_ver20", "lora_ver24", "lora_ver25", "lora_ver29", "lora_ver30", "lora_ver31", "lora_ver32", "lora_ver34", "lora_ver35", "lora_ver36", "lora_ver37", "lora_ver38", "lora_ver39", "lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52") and "A8" in row["obs"]["choices"]:
                    choice = "A8"
                else:
                    choice = next(iter(row["obs"]["choices"]))
            elif error and row["task"] == "C":
                choice = row["obs"]["c_policy"]["default"]
            if (error and audit["policy"] in ("lora_ver29", "lora_ver30", "lora_ver31", "lora_ver32", "lora_ver34", "lora_ver35", "lora_ver36", "lora_ver37", "lora_ver38", "lora_ver39", "lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52") and row["task"] == "C"
                    and row["obs"].get("robust") and "A7" in allowed.values()):
                choice = "A7"  # Match the robust fallback in selector.choose.
            if audit["policy"] == "lora_ver52" and "effective" not in row and "rewards" not in row:
                # A prompt label alone does not measure realized transfer.
                gain = None
            elif "effective" in row:
                before = row["before"]
                gain = (before-row["effective"][choice])/max(before, 1e-9)
            else:
                gain = min(row["rewards"][choice])
            return dict(id=row["id"], task=row["task"], model=path or MODEL, prompt=row["prompt"],
                        sampling_run=client.sampling_run_cuid, raw=raw, choice=choice, fallback=error,
                        target=row["label"], gain=gain, accepted=None if gain is None else gain > 0,
                        input=result.input_tokens, output=result.output_tokens, seconds=time.monotonic()-start)
        with ThreadPoolExecutor(3) as pool:
            for result in pool.map(infer,[r for r in dev if r["id"] not in prior]):
                append(out, result)
                print(name, result["id"], result["choice"], flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "compare"])
    parser.add_argument("panel", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("name")
    parser.add_argument("--rank", type=int, choices=[8, 16, 32, 64], default=16)
    parser.add_argument("--lr", type=float, default=.0001)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=417)
    parser.add_argument("--step-timeout", type=int, default=900, help="maximum seconds per training operation")
    parser.add_argument("--only", choices=("base", "sampler"), help="evaluate one side of the comparison")
    parser.add_argument("--reference", type=Path, help="private previous sampler receipt")
    parser.add_argument("--spot36", action="store_true", help="limit v36 sampler checks to seven prompts")
    parser.add_argument("--execute", action="store_true", help="start paid PyTRiO calls")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9-]{3,60}",args.name):
        raise ValueError("sampler name")
    run = args.output / args.name
    audit = read(args.panel/"audit.json")
    assert audit["sha256"] == digest(args.panel/"meta.json") and audit["policy"] in ("lora_ver4", "lora_ver6", "lora_ver10", "lora_ver14", "lora_ver16", "lora_ver17", "lora_ver18", "lora_ver19", "lora_ver20", "lora_ver24", "lora_ver25", "lora_ver29", "lora_ver30", "lora_ver31", "lora_ver32", "lora_ver34", "lora_ver35", "lora_ver36", "lora_ver37", "lora_ver38", "lora_ver39", "lora_ver40", "lora_ver41", "lora_ver42", "lora_ver43", "lora_ver44", "lora_ver45", "lora_ver46", "lora_ver47", "lora_ver48", "lora_ver49", "lora_ver50", "lora_ver51", "lora_ver52")
    rows = read(args.panel/"meta.json")
    tok = Tokenizer.from_file(str(args.tokenizer/"tokenizer.json"))
    template = SandboxedEnvironment().from_string(read(args.tokenizer/"tokenizer_config.json")["chat_template"])
    (train if args.action == "train" else compare)()
