"""A fixed seven-prompt routing check. Independent of candidate labels or scores."""
from collections import Counter


def sample(rows):
    limits = dict(A=1, B_init=1, B_update=1, C_init=1, C_first=2, C_later=1)
    chosen = []
    counts = Counter()
    # The training panel was shuffled with a recorded seed. Never inspect a
    # label, prediction or error to determine whether a prompt is included.
    for row in rows:
        if row["split"] != "dev":
            continue
        obs = row["obs"]
        if obs.get("failed") or obs["signal"] == "hold":
            continue
        k = row["task"]
        if k == "B":
            k += "_"+obs["signal"]
        if k == "C":
            k += "_init" if obs["signal"] == "init" else (
                "_first" if "A14" in obs["choices"] else "_later")
        if counts[k] < limits[k]:
            chosen.append(row)
            counts[k] += 1
    if counts != limits or len({r["prompt"] for r in chosen}) != 7:
        raise ValueError("expected seven distinct routing states")
    return chosen
