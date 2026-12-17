"""Summarize completed paired calls and produce a verifiable, redacted training note."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import mean


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def lines(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


def main(panel, run, output):
    trial = read(run/"config.json")
    weights = read(run/"weights.json")
    uid = read(run/"run.json")["run"]
    uri = weights["uri"]
    ck, = [c for c in weights["checkpoints"]["checkpoints"] if c["path"] == uri]
    assert weights["run"] == uid and ck["checkpoint_type"] == "sampler"
    assert trial["source"] == sha((panel/"meta.json").read_bytes())
    meta = read(panel/"meta.json")
    dev = {r["id"]: r for r in meta if r["split"] == "dev"}
    assert set(trial["ids"]) == {r["id"] for r in meta if r["split"] == "train"}
    updates = lines(run/"train.jsonl")
    assert all(r["run"] == uid for r in updates)
    log = [
        f'# {run.name} 训练记录', '',
        f'使用 PyTRiO 对 `{trial["model"]}` 进行 LoRA 微调，供 `{trial["policy"]}` 在合法动作中选择。'
        f'本记录对应 {ck["time"]}（UTC）保存的持久化 Sampler。训练及检查点标识以 SHA-256 对照，私有 URI 和原始回执由队伍留存。', '',
        '## 数据与训练', '',
        '只使用现场赛 v4 的公开训练文件。A 按类别连续块留出，B 前向切分并隔开 32 条记录，C 按剩余寿命重置分段。'
        '每次从同一父模型比较可用配置，分别使用原种子和加 50000 的训练随机种子。以两次相对本轮父件增益的较小值选择标签，'
        '差距很小时优先保留已改善的默认动作。训练只监督助手回答及结束标记。', '',
        f'- 训练 {len(trial["ids"])} 条，留出 {len(dev)} 条。训练父件种子 413、450、487、524、561，留出种子 598。留出样本评估动作选择，不能作为独立设备泛化或正式评测证据。',
        f'- Rank {trial["rank"]}，Adam 学习率 {trial["lr"]}，种子 {trial["seed"]}，每批最多 {trial["batch"]} 条，共 {len(updates)} 次优化更新。',
        f'- 各遍合计 {trial["input_tokens"]*trial["epochs"]:,} 个移位输入 token，其中 {trial["supervised"]*trial["epochs"]:,} 个参与监督。', '',
        '| 遍次 | 更新次数 | 监督 token | 按监督 token 加权的交叉熵 |',
        '|---|---:|---:|---:|']
    for epoch in range(trial["epochs"]):
        rows = [u for u in updates if u["epoch"] == epoch]
        assert Counter(i for u in rows for i in u["ids"]) == Counter(trial["ids"])
        n = sum(u["metrics"]["token_count"] for u in rows)
        assert n == trial["supervised"]
        log.append(f'| {epoch+1} | {len(rows)} | {int(n)} | {sum(u["metrics"]["loss_sum"] for u in rows)/n:.6f} |')
    log += ['', '## 相同输入下的配对推理', '',
            '两模型使用同一组留出提示、温度 0 和同一套解析及回退规则。命中数只统计合法且等于监督标签的原始动作。'
            '越界回退单列。两列属于动作诊断，数值不能换算为比赛分数。', '',
            '| 任务 | 样本 | 基础命中 | 微调命中 | 基础回退 | 微调回退 | 实际动作改变 |',
            '|---|---:|---:|---:|---:|---:|---:|']
    runs = []
    for name, expected in [("base", trial["model"]), ("sampler", uri)]:
        rows = lines(run/(name+".jsonl"))
        assert len(rows) == len(dev) and {x["id"] for x in rows} == set(dev)
        assert all(x["model"] == expected and x["prompt"] == dev[x["id"]]["prompt"] for x in rows)
        runs.append({x["id"]:x for x in rows})
    summary = {}
    for key in ("A","B","C","合计"):
        ids = [k for k,v in dev.items() if key in (v["task"], "合计")]
        hits = [sum(not a[i]["fallback"] and a[i]["choice"] == dev[i]["label"] for i in ids) for a in runs]
        bad = [sum(bool(a[i]["fallback"]) for i in ids) for a in runs]
        changes = sum(runs[0][i]["choice"] != runs[1][i]["choice"] for i in ids)
        log.append('| '+' | '.join(map(str,[key,len(ids),*hits,*bad,changes]))+' |')
        if key != "合计":
            summary[key] = {name: dict(
                counts=dict(Counter(a[i]["choice"] for i in ids)),
                mean_positive_gain=mean(max(0.0,g) for i in ids for g in dev[i]["rewards"][a[i]["choice"]]))
                for name, a in zip(("base","sampler"),runs)}
    log += ["", "## 选中动作在内部留出集上的单轮改善", "",
            "逐条按解析后的实际动作回查同父实验，在两套随机种子下分别模拟严格验收，负增益按保留父件记零，再对样本和种子取均值。"
            "A 给出 Macro-F1 增量（百分点），B、C 给出相对父件 RMSE 降幅。这里固定每个状态的父件，没有沿两种策略分别滚动十轮。", "",
            "| 任务 | 基础 | 微调 | 差值（百分点） |", "|---|---:|---:|---:|"]
    for task, arm in summary.items():
        a,b = [100*arm[k]["mean_positive_gain"] for k in ("base","sampler")]
        log.append(f"| {task} | {a:.3f} | {b:.3f} | {b-a:+.3f} |")
    log += ["", "## 逐步训练回执摘要", "",
            "| 步 | 遍次 | 样本数 | 监督 token | 损失均值 | 梯度范数 |",
            "|---:|---:|---:|---:|---:|---:|"]
    for number,u in enumerate(updates,1):
        log.append(f'| {number} | {u["epoch"]+1} | {len(u["ids"])} | {u["supervised"]} | '
                   f'{u["metrics"]["loss_mean"]:.6f} | {u["optim"]["metrics"]["grad_norm"]:.6f} |')
    log += ['', '## 回执校验', '',
            '对 ID 或 URI 原文按 UTF-8 编码计算 SHA-256，不附加换行。训练日志及训练面板按文件字节计算。', '',
            '| 项目 | SHA-256 |', '|---|---|']
    for key, value in [('训练任务 ID',sha(uid.encode())), ('检查点 ID',sha(ck["checkpoint_id"].encode())),
                        ('Sampler URI',sha(uri.encode())), ('训练日志',sha((run/"train.jsonl").read_bytes())),
                        ('训练面板',trial["source"]), ('参赛 ZIP',trial["archive"])]:
        log.append(f'| {key} | `{value}` |')
    log += ['', '复现脚本见 [training](../training/)。平台是否认可该训练记录及微调贡献，以实际提交校验和正式评测为准。']
    output.write_text("\n".join(log)+"\n")
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("panel", "run", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    main(args.panel, args.run, args.output)
