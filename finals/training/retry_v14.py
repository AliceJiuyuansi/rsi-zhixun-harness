"""Keep Shield's primary decisions and increase coverage of informative C retries."""
import collections
from hashlib import sha256
import json
from pathlib import Path
import sys


def build(root):
    out = root/"retry"
    out.mkdir(mode=0o700, exist_ok=False)
    audit = json.loads((root/"shield/audit.json").read_bytes())
    raw = (root/"shield/meta.json").read_bytes()
    assert sha256(raw).hexdigest() == audit["sha256"]
    rows = [r for r in json.loads(raw) if r["split"] != "train" or r["task"] != "C"
            or "failed" not in r["obs"]]
    seen = {r["prompt"] for r in rows}
    bins = collections.defaultdict(list)
    for group in ("guard", "horizon"):
        for r in map(json.loads, (root/group/"trials.jsonl").read_text().splitlines()):
            if (r["split"] != "train" or r["task"] != "C" or "failed" not in r["obs"]
                    or r["prompt"] in seen or r["margin"] <= 0):
                continue
            seen.add(r["prompt"])
            cost = r["effective"]
            assert "A8" in cost and cost["A8"] == r["before"]
            alternative = min(k for k in cost if cost[k] == min(cost.values()))
            # Require evidence of a material benefit before training another branch.
            if cost[alternative] >= .9*cost["A8"]:
                alternative = "A8"
                exposure = max(cost.values())-cost["A8"]
            else:
                exposure = cost["A8"]-cost[alternative]
            if exposure <= 0:
                continue
            r["label"] = alternative
            r["exposure"] = exposure/max(cost["A8"], .01)
            bins[alternative].append(r)
    for k, n in [("A8",48), ("A2",40), ("A0",16), ("A3",8)]:
        batch = sorted(bins[k], key=lambda r:-r["exposure"])
        for r in batch[:n]:
            r.pop("trials")
            rows.append(r)
    assert len(set(r["prompt"] for r in rows)) == len(rows)
    meta = out/"meta.json"
    meta.write_text(json.dumps(rows, ensure_ascii=False, allow_nan=False))
    train = [r for r in rows if r["split"] == "train"]
    audit.update(sha256=sha256(meta.read_bytes()).hexdigest(), train=len(train))
    (out/"audit.json").write_text(json.dumps(audit))
    print(len(train), collections.Counter((r["task"],r["label"]) for r in train))


if __name__ == "__main__":
    build(Path(sys.argv[1]))
