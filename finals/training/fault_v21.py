"""Exercise the two release ZIPs with synthetic replies on the sparse C replay.

Uses the local SDK host only. The injected explanation deliberately ignores
the token budget to test the action parser, not generation or resource use.
"""
from argparse import ArgumentParser
from contextlib import redirect_stdout
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from replay_transfer import replay


CASES = ("fault", "hold_init", "hold_update")
VERSIONS = ("v20", "v21")
EXPLANATION = (
    "从设备运行工况看，本批样本的剩余寿命估计存在不确定性。为了降低后续误差，我建议先比较历史窗口"
    "与新数据的偏差，再根据不同工况决定是否调整训练策略。单批偏差不一定能够代表未来趋势，"
    "还要检查更新是否损害设备寿命末期的稳定性，并在资源约束下保留可回退的父模型。"
    "如果候选在不同验证切片上表现不一致，应当重新评估风险，等待更充分的证据后再作训练决策。"
)


def check(directory, version, case, responses):
    rows = [json.loads(s) for s in (directory/"rounds.jsonl").read_text().splitlines()]
    scores = [json.loads(s) for s in (directory/"scores.jsonl").read_text().splitlines()]
    assert len(rows) == len(responses) == 10 and len(scores) == 5
    assert all(s["task"] == "C" and s["n"] == 5 and math.isfinite(s["rmse"]) for s in scores)
    invalid = fallback_fits = fallback_adopts = active = trained = adopted = 0
    for i, (r, raw) in enumerate(zip(rows, responses, strict=True)):
        assert r["dataset"] == "C" and r["round"] == i+1 and r["state_saved"]
        assert r["policy"] == "lora_ver"+version[1:]
        if i:
            assert r["parent_id"] == rows[i-1]["selected_id"]
        call, = r["calls"]
        key, results = r["choice"], r["results"]
        assert raw == call["raw"] == r["proposed"]
        assert key == call["choice"] and key in r["allowed"]
        assert set(results) <= {key}
        assert call["fallback"] == r["fallback_reason"]
        malformed = raw not in call["mapping"]
        assert bool(call["fallback"]) == malformed
        changed = r["selected_id"] != r["parent_id"]
        assert changed == (r["outcome"] == "adopt")
        assert r["model_adopted"] == (changed and not malformed)
        if malformed:
            invalid += 1
            assert not r["active_decision"] and not r["intervention"]
            expected = "A7" if version == "v21" and "A7" in r["allowed"] else "A8"
            assert key == expected
        else:
            assert call["mapping"][raw] == key
        if key == "A8":
            assert not changed and not results and not r["train_requested"]
            assert r["completed_trial_steps"] == 0
            if malformed:
                assert r["outcome"] == "invalid_hold"
            elif len(r["allowed"]) > 1:
                assert r["outcome"] == "active_hold" and r["active_decision"]
                assert r["voluntary_hold"]
                active += 1
            else:
                assert r["outcome"] == "hold"
            continue
        assert r["train_requested"] and r["completed_trial_steps"] > 0
        assert results[key]["source"] == ("fallback" if malformed else call["call_id"])
        if changed:
            assert r["selected"] == key and r["candidate_id"] == r["selected_id"]
            if r["signal"] == "update":
                assert results[key]["review"]["passed"]
        trained += 1
        adopted += int(changed)
        fallback_fits += int(malformed)
        fallback_adopts += int(malformed and changed)
    if case == "fault":
        assert responses[0] == "thermal" and EXPLANATION in responses
        assert rows[0]["choice"] == ("A0" if version == "v20" else "A7")
        assert invalid > 0 and (fallback_fits > 0) == (version == "v21")
    else:
        assert invalid == 0 and active > 0
        assert trained == (0 if case == "hold_init" else 1)
        if case == "hold_update":
            assert any(r["signal"] == "update" and r["outcome"] == "active_hold" for r in rows)
    return dict(rounds=len(rows), first=rows[0]["choice"], invalid=invalid, trained=trained,
                adopted=adopted, fallback_fits=fallback_fits, fallback_adopts=fallback_adopts,
                model_adopts=adopted-fallback_adopts, active_holds=active,
                rmse=math.sqrt(sum(s["rmse"]**2 for s in scores)/len(scores)))


def run(data, folder, version, case):
    responses = []

    def reply(frame):
        obs = json.loads(frame["messages"][-1]["content"])
        assert obs["task"] == "C" and "hold" in obs["choices"]
        if len(obs["choices"]) == 1 or case == "hold_init":
            raw = "hold"
        elif case == "hold_update":
            raw = "fusion" if not responses else "hold"
        else:
            raw = "thermal" if not responses else EXPLANATION
        responses.append(raw)
        return raw

    with TemporaryDirectory() as tmp, redirect_stdout(sys.stderr):
        replay(data, version, folder, Path(tmp), callback=reply, sparse=True)
    return check(folder, version, case, responses)


def main():
    if not __debug__:
        raise RuntimeError("this audit requires assertions")
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--worker", nargs=2, help="internal release and scenario")
    args = parser.parse_args()
    if args.worker:
        version, case = args.worker
        assert version in VERSIONS and case in CASES
        print(json.dumps(run(args.data, args.output, version, case), allow_nan=False))
        return
    # Keep imports and checkpoint caches isolated across both versions and cases.
    args.output.mkdir(parents=True, mode=0o700, exist_ok=False)
    summary = {}
    for version in VERSIONS:
        summary[version] = {}
        for case in CASES:
            dest = args.output/f"{version}-{case}"
            with dest.with_suffix(".log").open("x") as log:
                result = subprocess.run([sys.executable, "-B", __file__, str(args.data), str(dest),
                                         "--worker", version, case], check=True, text=True,
                                        stdout=subprocess.PIPE, stderr=log)
            summary[version][case] = json.loads(result.stdout)
    report = json.dumps(summary, allow_nan=False, indent=2)
    (args.output/"summary.json").write_text(report+"\n")
    print(report)


if __name__ == "__main__":
    main()
