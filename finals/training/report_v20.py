"""Reconcile fixed-action schedules separately from direct LoRA calls."""
from argparse import ArgumentParser
import csv
import json
from pathlib import Path
from statistics import median

from compare_v17 import read, key, summarize
from report_v17 import training, usage, lines, load, digest, ROOT


def save(path, result):
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def pairs(folder):
    results = {}
    versions = (16, 17, 18, 19, 20)
    with (folder/"paired.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "fold", "skip", "schedule", "offset", "count", "v20_initial",
                         *[f"v{v}_s{i}" for v in versions for i in range(1, 6)],
                         *[f"v{v}_retrospective" for v in versions]])
        for batch in ("primary", "confirm", "irregular", "retention"):
            groups = [read(folder/"eval"/f"{v}-{batch}.jsonl", v) for v in versions]
            # Only the opening action may vary across releases.
            def schedule(r):
                return key(dict(r, action=None))
            for rows in groups:
                assert len(set(map(schedule, rows))) == len(rows)
                assert list(map(schedule, rows)) == list(map(schedule, groups[0]))
                assert len({r["action"] for r in rows}) == 1
            for sparse in (True, False):
                paired = [p for p in zip(*groups, strict=True)
                          if bool(p[0]["schedule"]) == sparse and
                          (batch != "irregular" or p[0]["schedule"] > 1)]
                if not paired:
                    continue
                group = batch + ("-sparse" if sparse else "-dense")
                for triplet in paired:
                    a, *_, c = triplet
                    writer.writerow([group, a["fold"], a["skip"], a["schedule"], a["offset"], a["count"],
                                     c["action"], *[e for r in triplet for e in r["rmse"]],
                                     *[r.get("retrospective") for r in triplet]])
                def metrics(rows):
                    return dict(summarize(rows), initial=rows[0]["action"],
                                folds=[summarize([r for r in rows if r["fold"] == i]) for i in range(4)])
                results[group] = {f"v{v}": metrics(rows) for v, rows in zip(versions, zip(*paired))}
    save(folder/"paired.json", results)


def benchmark(folder):
    runs = lines(folder/"ims.jsonl")
    result = {}
    for updated in (True, False):
        group = [r for r in runs if r["updated"] == updated]
        assert len({r["batch_sha256"] for r in group}) == 1
        assert all(r["sha256"] == digest(ROOT/"dist"/f"lora_ver{r['version']}.zip")
                   and r["max_error"] < 1.e-8 for r in group)
        assert len({r["n"] for r in group}) == 1
        times = {}
        for v in (19, 20):
            values = [r["single"] for r in group if r["version"] == v]
            assert len(values) >= 3
            times[f"v{v}"] = median(values)
        result["updated" if updated else "initial"] = dict(times, n=group[0]["n"],
                                                          error=max(r["max_error"] for r in group))
    return result


def dev(folder, name):
    expected = {r["id"]: (r["prompt"], r["label"]) for r in load(folder/"risk/meta.json")
                if r["split"] == "dev"}
    result = {}
    for model in ("base", "sampler"):
        calls = lines(folder/name/(model+".jsonl"))
        assert len(calls) == len(expected)
        assert {c["id"]: (c["prompt"], c["target"]) for c in calls} == expected
        result[model] = dict(n=len(calls), invalid=sum(bool(c["fallback"]) for c in calls),
                             matched={k: sum(not c["fallback"] and c["choice"] == c["target"]
                                             for c in calls if c["task"] == k) for k in "ABC"})
    save(folder/"dev-summary.json", result)
    return result


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("name")
    parser.add_argument("v19", type=Path)
    parser.add_argument("v18", type=Path)
    parser.add_argument("v17", type=Path)
    parser.add_argument("v16", type=Path)
    args = parser.parse_args()
    d, p, v = args.folder, args.v17, args.v16
    pairs(d)
    save(d/"scorecard.json", dict(
        training=training(d, args.name), dev=dev(d, args.name), ims=benchmark(d),
        v16=usage(p, 16, v/"risk-direct", v/"lv16-abc-risk-r16-e2-s917/weights.json"),
        v17=usage(p, 17, p/"guard", p/"lv17-abc-guard-r16-e2-s1017/weights.json"),
        v18=usage(args.v18, 18, args.v18/"fleet", args.v18/"lv18-abc-cohort-r16-e2-s1218/weights.json"),
        v19=usage(args.v19, 19, args.v19/"fleet", args.v19/"lv19-abc-gate-r16-e3-s1219/weights.json"),
        v20=usage(d, 20, d/"fleet", d/args.name/"weights.json")))
