"""Archive private training receipts and verify the exact PyTRiO sampler. Read-only cloud access."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import random
import shutil
from tempfile import TemporaryDirectory
from datetime import datetime, timezone
from urllib.parse import urlsplit


def read(p):
    return json.loads(p.read_bytes())


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def register(rest, receipts, archive, label, record_url=None):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{1,78}", label):
        raise ValueError("invalid experiment name")
    if record_url:
        parts = urlsplit(record_url)
        if parts.scheme != "https" or not parts.hostname or parts.username or parts.password:
            raise ValueError("expected HTTPS training record")
    archive.mkdir(mode=0o700, parents=True, exist_ok=True)
    if (archive / label).exists():
        raise FileExistsError("use a new experiment label")
    filenames = ["config.json", "train.jsonl", "run.json", "weights.json"]
    with TemporaryDirectory(dir=archive) as tmp:
        folder = Path(tmp)
        for name in filenames:
            src = receipts / name
            if not src.is_file() or src.is_symlink():
                raise ValueError(name)
            shutil.copyfile(src, folder / name)
        config = read(folder / "config.json")
        weights = read(folder / "weights.json")
        uid = read(folder / "run.json")["run"]
        uri = weights["uri"]
        if not uri.startswith(f"trio://{uid}/sampler_weights/") or weights["run"] != uid:
            raise ValueError("sampler origin mismatch")
        steps = [json.loads(s) for s in (folder / "train.jsonl").read_text().splitlines() if s.strip()]
        if not steps or any(x["run"] != uid for x in steps):
            raise ValueError("training trace mismatch")
        if config.get("policy") == "lora_ver10" and config.get("balance"):
            # The panel size is not the number of examples sampled per epoch.
            # Reconstruct every balanced batch and check against the service trace.
            panel = receipts.parent/"panel"/"meta.json"
            if digest(panel) != config["source"]:
                raise ValueError("training panel checksum mismatch")
            rows = [r for r in read(panel) if r["split"] == "train"]
            if [r["id"] for r in rows] != config["ids"]:
                raise ValueError("training ids mismatch")
            expected = []
            for epoch in range(config["epochs"]):
                rng = random.Random(config["seed"]+epoch)
                groups = [[i for i, r in enumerate(rows) if r["label"] == key] for key in ("A0", "A7")]
                size = min(map(len, groups))
                order = [i for group in groups for i in rng.sample(group, size)]
                rng.shuffle(order)
                for j in range(0, len(order), config["batch"]):
                    expected.append((epoch, j, [rows[i]["id"] for i in order[j:j+config["batch"]]]))
            if ([(x["epoch"], x["offset"], x["ids"]) for x in steps] != expected or
                    any(x["supervised"] <= 0 or x["supervised"] != x["metrics"]["token_count"] for x in steps)):
                raise ValueError("incomplete balanced training trace")
        elif sum(x["supervised"] for x in steps) != config["supervised"] * config["epochs"]:
            raise ValueError("incomplete training trace")
        def match(data):
            item, = [x for x in data["checkpoints"] if x["path"] == uri and x["checkpoint_type"] == "sampler"]
            return item
        saved = match(weights["checkpoints"])
        live = match(rest.list_checkpoints(uid).result(timeout=30).model_dump(mode="json"))
        info = rest.get_training_run(uid).result(timeout=30).model_dump(mode="json")
        if (saved["checkpoint_id"] != live["checkpoint_id"] or info["training_run_id"] != uid
                or info["base_model"] != config["model"] or not info["is_lora"]
                or info["corrupted"] or info["lora_rank"] != config["rank"]):
            raise ValueError("cloud metadata mismatch")
        record = dict(label=label, model=config["model"], rank=config["rank"], steps=len(steps),
                      task=config["task"], run_id=uid, sampler_uri=uri, training_record_https=record_url,
                      checkpoint_id=live["checkpoint_id"], created=live["time"], expires_at=live["expires_at"],
                      checked_utc=datetime.now(timezone.utc).isoformat(),
                      hashes={name: digest(folder / name) for name in filenames})
        (folder / "record.json").write_text(json.dumps(record, indent=2, ensure_ascii=False)+"\n")
        (folder / "sampler.txt").write_text(uri+"\n")
        folder.rename(archive / label)
    return record


if __name__ == "__main__":
    import pytrio
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("receipts", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("label")
    parser.add_argument("--record-url")
    args = parser.parse_args()
    rest = pytrio.ServiceClient().create_rest_client()
    row = register(rest, args.receipts, args.archive, args.label, args.record_url)
    print(row["label"], row["steps"], row["checkpoint_id"])
