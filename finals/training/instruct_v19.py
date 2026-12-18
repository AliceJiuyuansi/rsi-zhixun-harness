"""Supplemental base control with explicit output instructions, separate from matched prompts."""
from argparse import ArgumentParser
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os

import sampler as s
from sampler import trio, s as selector


def control(folder, tokenizer, name):
    tok = s.Tokenizer.from_file(str(tokenizer/"tokenizer.json"))
    template = s.SandboxedEnvironment().from_string(s.read(tokenizer/"tokenizer_config.json")["chat_template"])
    audit = s.read(folder/"risk/audit.json")
    assert audit["policy"] in ("lora_ver19", "lora_ver20") and audit["sha256"] == s.digest(folder/"risk/meta.json")
    rows = [r for r in s.read(folder/"risk/meta.json") if r["split"] == "dev"]
    assert set(r["id"] for r in rows).isdisjoint(s.read(folder/name/"config.json")["ids"])
    path = folder/"instructed.jsonl"
    previous = {r["id"] for r in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
    service = trio.ServiceClient()
    client = service.create_sampling_client(s.MODEL)
    guide = ("只输出 choices 中一个候选名，不加解释。A 提高分类 F1，B 和 C 降低剩余寿命 RMSE。"
             "init 表示选择初始模型，update 表示用新增训练集更新。更新的 x 依次是样本数、"
             "真值减估计的中位数、高估比例乘十、前推偏差和可选的寿命与分歧统计。hold 表示保留父模型。")
    def infer(row):
        msgs = [dict(role="system", content=guide)] + selector.transfer_messages(row["obs"])
        prompt = template.render(messages=msgs, add_generation_prompt=True, enable_thinking=False)
        ids = tok.encode(prompt, add_special_tokens=False).ids
        result = client.sample(trio.ModelInput.from_ints(ids), sampling_params=trio.SamplingParams(
            max_tokens=40, temperature=0, top_p=1, stop=["<|im_end|>", "<|endoftext|>"])).result(timeout=900)
        seq, = result.sequences
        raw = seq.text if seq.text is not None else tok.decode(seq.tokens)
        names = selector.names(row["obs"])
        mapping = {names[k]:k for k in row["obs"]["choices"]}
        label, error = selector.parse_method(raw, mapping)
        return dict(id=row["id"], task=row["task"], target=row["label"], choice=mapping.get(label),
                    error=error, raw=raw, prompt=s.sha256(prompt.encode()).hexdigest(),
                    model=s.MODEL, sampling_run=client.sampling_run_cuid)
    with ThreadPoolExecutor(3) as pool:
        for result in pool.map(infer, [r for r in rows if r["id"] not in previous]):
            s.append(path, result)
    results = list(map(json.loads, path.read_text().splitlines()))
    assert len(results) == len(rows) and {r["id"] for r in results} == {r["id"] for r in rows}
    print(len(results), sum(bool(r["error"]) for r in results),
          sum(r["choice"] == r["target"] and not r["error"] for r in results))


if __name__ == "__main__":
    os.umask(0o077)
    cli = ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("tokenizer", type=Path)
    cli.add_argument("name")
    cli.add_argument("--execute", action="store_true", required=True)
    args = cli.parse_args()
    control(args.folder, args.tokenizer, args.name)
