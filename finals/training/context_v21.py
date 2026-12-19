"""Compare two packaged C policies with and without a synthetic Chinese brief.

The same private sampler and six development states are used in all four arms.
This probes prompt and menu sensitivity, not performance on a contest run.
"""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen3.5-4B"
BRIEF = (
    "你在一家工业设备运维团队负责选择寿命预测模型的更新策略。现场人员会分批交接传感器记录，"
    "部分设备尚处在稳定运行阶段，另一些设备已经出现明显磨损。运行工况和采样间隔可能改变，"
    "不同阶段的误差也可能方向相反。请综合考虑当前阶段、近期预测偏差、历史表现及剩余训练资源。"
    "每次决策前，工程师会向你提供一份状态摘要和本轮候选清单。你可以选择一种更新方法，"
    "也可以保留上次通过验收的模型。如果上一项候选未通过复核，重试时只考虑本次清单中仍可用的方法。"
    "训练器只允许用已经发布的训练样本拟合模型和统计量。验证集只供评估和选择，"
    "未来批次的答案不可用于决策。一次至多训练一个候选，更新后还需评估历史工况下的性能。"
    "运维人员在交接班时需要解释每次训练行为。请说明为什么要更新或保留模型，"
    "指出所依赖的证据和可能的退化风险，并遵守本轮请求中规定的回答格式。"
)


def packaged_selector(version):
    archive = ROOT/"dist"/f"lora_ver{version}.zip"
    digest = sha256(archive.read_bytes()).hexdigest()
    if f"{digest}  {archive.name}" not in (ROOT/"SHA256SUMS").read_text().splitlines():
        raise ValueError(f"unverified archive {archive.name}")
    # zipimport loads each selector and its JSON parser from the same ZIP.
    # Drop cached modules from the previous arm before resolving absolute imports.
    names = ("selector", "baselines", "baselines.data")
    saved = {k: sys.modules.pop(k) for k in names if k in sys.modules}
    root = archive/"src"
    sys.path.insert(0, str(root))
    try:
        selector = import_module("selector")
        if (Path(selector.__file__) != root/"selector.py" or
                Path(sys.modules["baselines.data"].__file__) != root/"baselines/data.py"):
            raise ImportError("unexpected selector or parser origin")
        return selector, digest
    finally:
        sys.path.pop(0)
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


def states(panel, archive):
    raw = (panel/"meta.json").read_bytes()
    audit = json.loads((panel/"audit.json").read_bytes())
    if (audit["policy"] != "lora_ver20" or audit["archive"] != archive or
            audit["sha256"] != sha256(raw).hexdigest()):
        raise ValueError("panel and v20 release do not match")
    unique = {}
    for row in json.loads(raw):
        if (row["split"] == "dev" and row["task"] == "C" and
                row["obs"]["signal"] == "update"):
            unique.setdefault(row["prompt"], row)
    eligible = list(unique.values())
    chosen = eligible[:6]
    if len(chosen) != 6:
        raise ValueError("expected six distinct C development updates")
    # The panel groups retries at the end. Reserve the last slot if necessary.
    if not any(r["obs"].get("failed") for r in chosen):
        retry = next((r for r in eligible[6:] if r["obs"].get("failed")), None)
        if retry:
            chosen[-1] = retry
    return chosen


def contextual(messages, brief=BRIEF):
    copy = deepcopy(messages)
    if copy[0]["role"] == "system":
        copy[0]["content"] = brief + "\n\n" + copy[0]["content"]
    else:
        copy.insert(0, {"role": "system", "content": brief})
    return copy


def prompts(rows, releases):
    for row in rows:
        for version, (selector, digest) in releases.items():
            obs = deepcopy(row["obs"])
            if version == 21:
                obs["robust"] = True
                obs["choices"] = {k: v for k, v in obs["choices"].items() if k in ("A0", "A7", "A8")}
                obs["choices"].setdefault("A8", None)
            msgs = selector.transfer_messages(obs)
            if version == 20 and sha256(selector.dump(msgs).encode()).hexdigest() != row["prompt"]:
                raise ValueError("v20 prompt does not match the recorded development prompt")
            named = selector.names(obs)
            mapping = {named[k]: k for k in obs["choices"]}
            for arm, payload in (("plain", msgs), ("brief", contextual(msgs))):
                yield dict(id=row["id"], dev_prompt=row["prompt"], version=version, archive=digest,
                           arm=arm, retry=bool(obs.get("failed")), mapping=mapping, messages=payload,
                           prompt=sha256(selector.dump(payload).encode()).hexdigest())


def measure(args, jobs, releases):
    import pytrio as trio
    from jinja2.sandbox import SandboxedEnvironment
    from tokenizers import Tokenizer

    uri = json.loads(args.weights.read_bytes())["uri"]
    if not isinstance(uri, str) or not uri.startswith("trio://"):
        raise ValueError("expected a private sampler receipt")
    tokenizer = Tokenizer.from_file(str(args.tokenizer/"tokenizer.json"))
    template = SandboxedEnvironment().from_string(
        json.loads((args.tokenizer/"tokenizer_config.json").read_bytes())["chat_template"])
    client = trio.ServiceClient().create_sampling_client(MODEL, model_path=uri)

    def infer(job):
        text = template.render(messages=job["messages"], add_generation_prompt=True, enable_thinking=False)
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        result = client.sample(trio.ModelInput.from_ints(ids), sampling_params=trio.SamplingParams(
            max_tokens=job.get("budget", 10 if job["version"] == 21 else 40), temperature=0, top_p=1, stop=["<|im_end|>", "<|endoftext|>"])).result(timeout=900)
        seq, = result.sequences
        raw = seq.text if seq.text is not None else tokenizer.decode(seq.tokens)
        selector = releases[job["version"]][0]
        name, error = selector.parse_method(raw, job["mapping"])
        return dict(job, model=uri, sampling_run=client.sampling_run_cuid, raw=raw, fallback=error,
                    valid=error is None, choice=job["mapping"][name] if error is None else None,
                    input=result.input_tokens, output=result.output_tokens)

    with ThreadPoolExecutor(3) as pool:
        yield from pool.map(infer, jobs)


def summary(results, versions=(20, 21)):
    report = {}
    for version in versions:
        group = [r for r in results if r["version"] == version]
        metrics = {}
        for arm in ("plain", "brief"):
            batch = [r for r in group if r["arm"] == arm]
            valid = sum(r["valid"] for r in batch)
            metrics[arm] = dict(n=len(batch), valid=valid, valid_rate=valid/len(batch),
                                hold=sum(r["choice"] == "A8" for r in batch),
                                input_tokens=sum(r["input"] for r in batch))
        pairs = zip(group[::2], group[1::2], strict=True)
        metrics["both_valid_same_action"] = sum(a["valid"] and b["valid"] and a["choice"] == b["choice"]
                                                for a, b in pairs)
        report[f"v{version}"] = metrics
    return report


def main():
    os.umask(0o077)
    parser = ArgumentParser(description=__doc__)
    for key in ("panel", "tokenizer", "weights", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--execute", action="store_true", help="issue 24 paid PyTRiO calls")
    args = parser.parse_args()
    releases = {v: packaged_selector(v) for v in (20, 21)}
    rows = states(args.panel, releases[20][1])
    jobs = list(prompts(rows, releases))
    if not args.execute:
        print(json.dumps(dict(calls_planned=len(jobs), retries=sum(bool(r["obs"].get("failed")) for r in rows))))
        return
    args.output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    results = []
    with args.output.open("x", encoding="utf-8") as stream:
        for result in measure(args, jobs, releases):
            print(json.dumps(result, ensure_ascii=False, allow_nan=False), file=stream, flush=True)
            results.append(result)
    print(json.dumps(summary(results), allow_nan=False))


if __name__ == "__main__":
    main()
