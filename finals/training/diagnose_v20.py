"""Compare scripts and quantify one-step headroom separately from real inference."""
from argparse import ArgumentParser
from pathlib import Path
import numpy as np

from compare_v17 import read, summarize, key
from report_v20 import save, lines, digest, ROOT


def control(folder):
    table = {}
    for version in (19, 20):
        for density in ("sparse", "dense"):
            name = f"{version}-{density}"
            p = folder/"controls"/name/"sdk"
            assert (p/"zip.sha256").read_text() == digest(ROOT/"dist"/f"lora_ver{version}.zip")
            rows = [r for r in lines(p/"rounds.jsonl") if r["dataset"] == "C"]
            assert all(not r["fallback_reason"] for r in rows)
            scores = [r for r in lines(p/"scores.jsonl") if r["task"] == "C"]
            n = sum(r["n"] for r in scores)
            assert n == (25 if density == "sparse" else 63)
            bearing = [r for r in lines(p/"rounds.jsonl") if r["dataset"] == "B"]
            table[name] = dict(b_cpu=sum(r["cpu"] for r in bearing),
                               b_choices=[r["choice"] for r in bearing],
                               stages=[r["rmse"] for r in scores],
                               pooled=(sum(r["rmse"]**2*r["n"] for r in scores)/n)**.5,
                               adopted=[r["round"] for r in rows if r["model_adopted"]])
    return table


def oracle(folder):
    result = {}
    for group in ("primary", "confirm", "irregular", "retention"):
        paired = []
        for v in (19, 20):
            rows = read(folder/"eval"/f"{v}-{group}.jsonl", v)
            # Exclude the repeated evenly spaced schedules from the irregular group.
            paired.append([r for r in rows if r["schedule"] > int(group == "irregular")])
        a, b = paired
        assert list(map(key, a)) == list(map(key, b))
        actual = np.asarray([r["rmse"] for r in b])
        earlier = np.asarray([r["rmse"] for r in a])
        menu = [r["alternatives"] for r in b]
        chosen = [[m["A7"] for m in seq] for seq in menu]
        np.testing.assert_allclose(actual[:, 1:]**2, chosen, atol=1.e-8)
        lower = [[min(m.values()) for m in seq] for seq in menu]
        s = (actual**2-earlier**2).mean(1)
        result[group] = dict(v19=summarize(a), v20=summarize(b),
                             better=int((s < -1.e-8).sum()), worse=int((s > 1.e-8).sum()),
                             one_step=np.sqrt(np.mean(lower, axis=0)).tolist())
    return result


if __name__ == "__main__":
    cli = ArgumentParser()
    cli.add_argument("folder", type=Path)
    d = cli.parse_args().folder
    save(d/"fixed-control.json", control(d))
    save(d/"headroom.json", oracle(d))
    if (d/"cautious").exists():
        save(d/"cautious.json", {
            f"v{v}": summarize([r for r in read(d/"cautious"/f"{v}.jsonl", v) if r["schedule"]])
            for v in (19, 20)
        })
