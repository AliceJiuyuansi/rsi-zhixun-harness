"""Pair ver49 SDK trajectories with ver48, ver47, ver46, ver45, ver44, ver43, ver42, ver41, ver40 or ver37 and audit the readout.

No service calls. Verify the exact schedules, parent lineage, calls, selected
checkpoints and whether a temporary forecast actually went into service.
"""
from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

import numpy as np

from bench_random_v34 import archive, bench, inspect, sampler, summary


def read(p):
    return json.loads(p.read_bytes())


def audit(root, job, version, rows):
    log = bench.read(bench.folder(root, job, version), "rounds")
    first = log[2]
    choice = first["choice"]
    rate = first["results"].get(choice, {}).get("review", {}).get("rate", {})
    active = bool(first["model_adopted"] and rate.get("active"))
    accepted = rate if "gain" in rate else rate.get("after_recovery", {})
    if active:
        assert accepted["gain"] > 0. or rate.get("transition_mass", 0.) > 0.
        assert log[3]["parent_id"] == first["candidate_id"]
    overlay = bool(active and rate.get("overlay"))
    if overlay:
        assert first["new_train"] == 4 and log[4]["new_train"] == 8
    terminal = [bool(r["model_adopted"] and r["results"][r["choice"]].get("review", {})
                     .get("terminal", {}).get("gain", 0.)) for r in log[::2]]
    trend = bool(active and rate.get("trend_active"))
    evidence = rate.get("trend_validation", {})
    follow = [r["results"].get(r["choice"], {}).get("review", {}).get("trend_followup")
              for r in log[4::2]]
    follow = [a for a in follow if a]
    if version == "v49" and rate.get("active"):
        assert "trend_active" in rate and "cadence_active" in rate
        assert "interval_active" in rate and "progress_active" in rate
        if rate["progress_active"]:
            assert rate["interval_active"] and not overlay and "short_life" in rate
            assert not rate.get("interval_retained")
        if rate["interval_active"]:
            assert rate["cadence_active"] and rate["interval_scale"] > 0.
        assert "transition_active" in rate
        if rate["transition_active"]:
            assert 0. < rate["transition_mass"] <= 1.
            assert evidence["component"] == "transition49"
            assert all(a["component"] == "transition49" for a in follow)
        elif rate["cadence_active"]:
            component = ("progress48" if rate["progress_active"] else
                         "interval47" if rate["interval_active"] else "cadence46")
            assert trend and evidence.get("component") == component
            assert all(a.get("component") == component for a in follow)
    if trend:
        assert evidence and 0 <= evidence["changed"] <= evidence["n"]
    rows.append(dict(transition=bool(active and rate.get("transition_active")),
                     recovery=bool(active and rate.get("transition_recovery")),
                     retained=bool(active and rate.get("interval_retained")),
                     progress=bool(active and rate.get("progress_active")),
                     interval=bool(active and rate.get("interval_active")), trend=trend, cadence=bool(active and rate.get("cadence_active")),
                     validation_changes=evidence.get("changed", 0),
                     follow=sum(a["n"] for a in follow),
                     follow_changes=sum(a["changed"] for a in follow),
                     terminal=terminal, initial=log[0]["choice"], choice=choice, active=active,
                     overlay=overlay, gain=accepted["gain"] if active else 0.,
                     later=[r["choice"] for r in log[4::2]]))


def decisions(rows):
    return dict(terminal=np.sum([r["terminal"] for r in rows], axis=0).tolist(),
                initial=Counter(r["initial"] for r in rows),
                first_update=Counter(r["choice"] for r in rows),
                active=sum(r["active"] for r in rows),
                overlay=sum(r["overlay"] for r in rows),
                trend_active=sum(r["trend"] for r in rows),
                interval_retained=sum(r["retained"] for r in rows),
                transition_active=sum(r["transition"] for r in rows),
                transition_recovery=sum(r["recovery"] for r in rows),
                progress_active=sum(r["progress"] for r in rows),
                interval_active=sum(r["interval"] for r in rows),
                cadence_active=sum(r["cadence"] for r in rows),
                validation_changes=sum(r["validation_changes"] for r in rows),
                followup_rows=sum(r["follow"] for r in rows),
                followup_changes=sum(r["follow_changes"] for r in rows),
                strength=Counter(str(r["gain"]) for r in rows),
                later=Counter(a for r in rows for a in r["later"]))


def compare(rows, old):
    base, new = [summary(rows, [name])[name] for name in (old, "checked")]
    delta = np.array([[r["checked"]["rmse"]-r[old]["rmse"],
                       *np.subtract(r["checked"]["stages"], r[old]["stages"]),
                       r["checked"]["final"]-r[old]["final"]] for r in rows])
    return {"count": len(rows), old: base, "checked": new,
            "better": (delta < -1.e-7).sum(0).tolist(),
            "worse": (delta > 1.e-7).sum(0).tolist()}


def check(baseline, candidate, weights=None):
    ref, test = (read(p/"manifest.json") for p in (baseline, candidate))
    assert ref["source"] == test["source"] and ref["jobs"] == test["jobs"]
    jobs = test["jobs"]
    assert len(jobs) == len({j["scored"] for j in jobs}) and len(jobs) in (12, 36)
    assert {j["device"] for j in jobs} == set(range(4))
    if len(jobs) == 12:
        assert {j["seed"] for j in jobs} == {3910001, 3910037, 3910081}
    assert ref["policy"] in ("live", "fixed")
    version = "48" if "v48" in ref["packages"] else "47" if "v47" in ref["packages"] else "46" if "v46" in ref["packages"] else "45" if "v45" in ref["packages"] else "44" if "v44" in ref["packages"] else "43" if "v43" in ref["packages"] else "42" if "v42" in ref["packages"] else "41" if "v41" in ref["packages"] else "40" if "v40" in ref["packages"] else "37"
    old = "ver"+version
    baseline_uri = None
    if ref["policy"] == "live":
        assert weights and version in ("48", "47", "46", "45", "44", "43", "42", "41", "40")
        baseline_uri = sampler(weights)
    else:
        assert ref["actions"] == (["flight", "arrival-balance"] if version == "37" else
                                  ["clock", "rate-balance"])
    assert ref["packages"]["v"+version] == archive(version)
    assert test["packages"]["v49"] == archive("49")
    uri = None
    if weights:
        assert test["policy"] == "live"
        from fit_v40 import check as check_transfer
        check_transfer(read(weights.parent/"config.json")["archive"], archive("40"))
        uri = sampler(weights)
    else:
        assert test["policy"] == "fixed" and test["actions"] == ["clock", "rate-balance"]
    rows, sessions, prior, actual = [], set(), [], []
    for job in jobs:
        pair, prev, _ = inspect(baseline, job, "v"+version, archive(version), ref.get("actions"), baseline_uri)
        other, new, session = inspect(candidate, job, "v49", archive("49"), test.get("actions"), uri)
        assert other == pair and not prev["fallback"] and not new["fallback"]
        if uri:
            assert session and session not in sessions
            sessions.add(session)
            assert len(bench.read(bench.folder(candidate, job, "v49"), "calls")) == 10
        audit(baseline, job, "v"+version, prior)
        audit(candidate, job, "v49", actual)
        rows.append({old: prev, "checked": new, "device": job["device"]})
    return dict(**compare(rows, old), calls=len(sessions)*10,
                order=["pooled", "S1", "S2", "S3", "S4", "S5", "final"],
                baseline_decisions=decisions(prior), decisions=decisions(actual),
                devices=[compare([r for r in rows if r["device"] == d], old) for d in range(4)])


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("baseline", type=Path)
    cli.add_argument("candidate", type=Path)
    cli.add_argument("--weights", type=Path, help="required for recorded live runs")
    print(json.dumps(check(**vars(cli.parse_args())), indent=2, allow_nan=False))
