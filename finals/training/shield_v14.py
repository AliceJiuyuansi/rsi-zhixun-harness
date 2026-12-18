"""Include missed negative examples and require a material gain to switch C actions."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import statistics
import sys


def build(root):
    target = root/"shield"
    target.mkdir(mode=0o700, exist_ok=False)
    guard = json.loads((root/"guard/meta.json").read_bytes())
    audit = json.loads((root/"guard/audit.json").read_bytes())
    assert sha256((root/"guard/meta.json").read_bytes()).hexdigest() == audit["sha256"]
    rows = [r for r in guard if r["split"] == "dev" or r["task"] != "C" or r["obs"]["signal"] == "init"]
    seen = {r["prompt"] for r in rows}
    candidates = []
    for folder in ("guard", "horizon"):
        config = json.loads((root/folder/"audit.json").read_bytes())
        assert all(config[k] == audit[k] for k in ("archive", "data"))
        for r in map(json.loads, (root/folder/"trials.jsonl").read_text().splitlines()):
            if (r["task"] == "C" and r["split"] == "train" and r["obs"]["signal"] == "update"
                    and r["margin"] > 0 and r["prompt"] not in seen):
                candidates.append(r)
                seen.add(r["prompt"])
    # Training-only scale for method uncertainty. Keep the established action
    # or hold after rejection if the advantage is below this resolution.
    threshold = statistics.quantiles((r["margin"] for r in candidates), n=10)[-1]
    for retry, limit in [(False, 108), (True, 36)]:
        batch = [r for r in candidates if ("failed" in r["obs"]) == retry]
        anchor = "A8" if retry else "A7"
        for r in batch:
            scores = r["effective"]
            if scores[anchor]-min(scores.values()) <= threshold:
                r["label"] = anchor
            # Rank by exposure to loss in squared error, including when no
            # action improves the parent but the wrong one can do damage.
            r["risk"] = max(scores.values())**2-min(scores.values())**2
        negatives = [r for r in batch if min(r["effective"].values()) >= r["before"]]
        positives = [r for r in batch if min(r["effective"].values()) < r["before"]]
        for group in (negatives, positives):
            group.sort(key=lambda r: -r["risk"])
            rows.extend({k:v for k,v in r.items() if k != "trials"} for r in group[:limit//2])
    assert len(set(r["prompt"] for r in rows)) == len(rows)
    out = target/"meta.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, allow_nan=False))
    train = [r for r in rows if r["split"] == "train"]
    audit.update(sha256=sha256(out.read_bytes()).hexdigest(), train=len(train), margin=threshold)
    (target/"audit.json").write_text(json.dumps(audit))
    print(len(train), threshold, Counter((r["task"], r["label"]) for r in train))


if __name__ == "__main__":
    build(Path(sys.argv[1]))
