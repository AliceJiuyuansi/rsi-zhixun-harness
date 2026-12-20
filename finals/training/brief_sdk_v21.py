"""Run a complete C replay under an additional synthetic maintenance brief."""
import argparse
import json
from state_check_v36 import state_ok
import math
import os
from pathlib import Path
import tempfile

from context_v21 import contextual
from evaluate_v15 import service
from replay_transfer import append, replay


NEUTRAL = (
    "工业时序模型在线维护任务。每个设备任务都有一个独立的初始模型。系统分批提供可用的训练数据，"
    "公开验证数据用来评估候选模型。运行期间可能出现工况漂移、观测噪声以及样本量变化。"
    "每次决策都要考虑下一阶段的预测误差、最差阶段表现、跨阶段稳定性和计算资源。"
    "本任务关注剩余寿命估计。回归误差越低越好。相邻样本的使用条件可能发生变化，"
    "校准时需同时关注新增数据和历史表现。只有通过验收的模型才会在后续阶段中使用。"
)


def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    uri = json.loads(args.weights.read_bytes())["uri"]
    args.policy = "live"
    with service(args) as proc, tempfile.TemporaryDirectory() as t:
        def decide(frame):
            messages = frame["messages"] if args.native else contextual(frame["messages"])
            if args.neutral:
                assert messages[0]["role"] == "system" and len(frame["messages"]) == 1
                messages[0]["content"] = NEUTRAL
            print(json.dumps([messages]), file=proc.stdin, flush=True)
            reply = json.loads(proc.stdout.readline())
            assert reply["messages"] == messages and reply["model"] == uri
            append(args.output/"calls.jsonl", reply)
            return reply["raw"]
        replay(args.data, args.version, args.output/"sdk", Path(t), 390, decide, sparse=True,
               held_device=args.device, schedule=getattr(args, "schedule", "sparse"))

    def read(path):
        return [json.loads(line) for line in (args.output/path).read_text().splitlines()]
    rounds, scores = read("sdk/rounds.jsonl"), read("sdk/scores.jsonl")
    calls = read("calls.jsonl")
    assert len(calls) == len(rounds) == 10 and len(scores) == 5
    for r, c in zip(rounds, calls, strict=True):
        assert r["calls"][0]["observation"] == json.loads(c["messages"][-1]["content"])
        assert r["calls"][0]["raw"] == c["raw"] and len(r["results"]) <= 1
        assert state_ok(r) and r["choice"] in r["allowed"]
        if r["fallback_reason"]:
            assert not r["model_adopted"] and not r["active_decision"]
    stages = [s["rmse"] for s in scores]
    summary = dict(stages=stages, pooled=math.sqrt(sum(s*s for s in stages)/5),
                   fallback=sum(bool(r["fallback_reason"]) for r in rounds),
                   tokens=sum(c["input"]+c["output"] for c in calls),
                   first=rounds[0]["choice"], active=sum(r["model_adopted"] for r in rounds),
                   actions=[[r["choice"], r["outcome"]] for r in rounds])
    (args.output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(summary)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser()
    for key in ["data", "output", "weights", "tokenizer", "python"]:
        cli.add_argument(key, type=Path)
    cli.add_argument("version", choices=["v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", "v32", "v33", "v34", "v35", "v36"])
    context = cli.add_mutually_exclusive_group()
    context.add_argument("--native", action="store_true", help="use unmodified ZIP messages")
    context.add_argument("--neutral", action="store_true")
    cli.add_argument("--execute", action="store_true", required=True, help="10 paid sampler calls")
    cli.add_argument("--schedule", choices=("sparse", "early", "middle", "late"), default="sparse")
    cli.add_argument("--device", type=int, choices=range(4), help="hold out this complete training device")
    run(cli.parse_args())
