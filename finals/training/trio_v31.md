# lora_ver31 共享 LoRA 训练和回放

[版本报告](../records/lora_ver31.md) · [ver30 监督构造](trio_v30.md) · [训练程序](sampler.py) · [训练核对](trio_audit_v31.py) · [B 检查点复测](trio_trace_v31.py)

| 代码 | 训练记录 | B_DRAWS | FORWARD_INIT | MIN_SPREAD | 每遍总数 | BATCH | SEED |
|---|---|---:|---:|---:|---:|---:|---:|
| rc2 | [lv31-abc-clock-r16-e5-s3030](../records/lv31-abc-clock-r16-e5-s3030.md) | 69 | 12 | 0.01 | 211 | 43 | 3030 |
| rc2 | [lv31-abc-memory-r16-e5-s3131](../records/lv31-abc-memory-r16-e5-s3131.md) | 138 | 22 | 0.01 | 280 | 56 | 3131 |
| rc3 | [lv31-abc-review-r16-e5-s3030](../records/lv31-abc-review-r16-e5-s3030.md) | 69 | 12 | 0.01 | 211 | 43 | 3030 |

使用 [rc2 重建程序](rebuild_rc2_v31.py) 单独复现两个对照。在仓库的 finals 下运行 `python training/rebuild_rc2_v31.py "$CONTROL"`，CONTROL 为仓库外尚不存在的目录。随后进入 `"$CONTROL/finals"` 执行下方命令。rc3 直接使用当前源码。各次训练均须使用对应的 ZIP、B 监督和 Oracle。两个代码包的开发提示可能不同。

以上设置均为 RANK=16、EPOCHS=5、LR=0.0001。两个对照试验同时改变了 B 训练样本占比、批量和种子，不能单独推断样本占比带来的因果收益。

## 实验控制

- 首先在 B 公开训练集内部从同一父模型评估合法候选，得到训练用动作标签、各动作风险和开发提示。每个候选只能看到当时已释放的训练样本。连续留出 120 条用于训练集内部验收，再向后评估 78 条以构造 B 启动标签。更新任务仅在训练集内部对来源验收行施加 0.7 或 1.4 倍的传感器增益扰动，保留无扰动的独立对照。更新标签由下一批、剩余批次冻结预测和截至当前的验收行共同决定。公开验证不用于拟合模型、变换或动作标签。
- [合并程序](trio_panel_v31.py)核对 Oracle 和训练 ZIP 的摘要，按打包后的 selector 重新生成提示。B 的训练提示与开发提示按摘要检查隔离。沿用 ver30 发布训练的 A、C 提示和标签。A 每遍 13 条，C 每遍 129 条。C 延续相同的确定性上下文增强，43 条训练样本加入合成运维说明。开发提示不增强。
- 设置 MIN_SPREAD 时，B 更新和重试仅保留最差风险高于最小风险 × (1 + MIN_SPREAD) 的状态。全部候选都被拒绝时，真实风险往往完全相同。过滤这类重复状态可避免把等价误判成保留父模型占优。只有一个合法保留动作的请求另行保留。
- B_DRAWS 为正整数时，从通过筛选的集合中按任务阶段、重试状态和目标动作分组。FORWARD_INIT 指定留给连续前向验收启动提示的数量，其他名额分给其余场景。优先保留相对次优动作的风险降幅较大的状态，在各组之间轮流抽取。若需求超过 B 行数则从头补抽并分配独立编号。每遍抽取 69 条 B 示例时，A、C 的原始样本位置也与 ver30 一致。
- 用 Qwen/Qwen3.5-4B 从基础模型新建适配器，按 seed 加当前遍号打乱，优化器 Adam。监督仅施加于合法动作英文名和结束标记。各次独立训练都保存训练样本摘要、每步 token 计数、真实返回、检查点及云端核验记录。原始数据、私有路径、权重和回执不随公开代码上传。

## 环境与复现

在仓库的 finals 下执行。使用 Python 3.11、NumPy 1.26.4 和官方 SDK 1.0.10。PT 指向已登录 PyTRiO 的 Python 3.12，训练环境使用 PyTRiO 0.2.10、tokenizers 0.23.3 和 Jinja2 3.1.6。TOK 指向 Qwen3.5-4B 的分词器目录，DATA 是官方 v4 数据根目录，LOG 是本次私有输出目录。所有目录用绝对路径。

PRIOR 为 ver30 发布训练 focus 的 panel 目录，REFERENCE 为同一训练的完整私有回放目录，含 ab、native、brief、full。[B 候选实验](bearing_oracle_v31.py)从公开训练集生成 B_INPUT 和 ORACLE。下列命令中，LOG 需要使用新的目录，以免覆盖历史样本。训练设置使用相应训练记录的 EPOCHS、BATCH、SEED、LR、RANK、B_DRAWS、FORWARD_INIT 和 MIN_SPREAD。NAME 使用全新训练编号。

```bash
set -eu
umask 077
unset PYTHONPATH
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir "$LOG"
python package.py lora_ver30
python package.py lora_ver31
python training/bearing_oracle_v31.py "$DATA" "$LOG/oracle" --sdk
B_INPUT="$LOG/oracle/bpanel.json"
ORACLE="$LOG/oracle/oracle.json"
python training/trio_panel_v31.py "$PRIOR" "$B_INPUT" "$ORACLE" "$LOG/panel" --b-draws "$B_DRAWS" \
  --forward-init "$FORWARD_INIT" --min-spread "$MIN_SPREAD"
"$PT" -B training/sampler.py train "$LOG/panel" "$TOK" "$LOG" "$NAME" \
  --rank "$RANK" --epochs "$EPOCHS" --batch "$BATCH" --seed "$SEED" --lr "$LR"
```

前一段仅核对样本和 token，不调用在线模型。下列带有 `--execute` 的命令执行付费训练或推理。每次保存都使用唯一名称。

```bash
"$PT" -B training/sampler.py train "$LOG/panel" "$TOK" "$LOG" "$NAME" \
  --rank "$RANK" --epochs "$EPOCHS" --batch "$BATCH" --seed "$SEED" --lr "$LR" --execute
"$PT" -B record_sampler.py "$LOG/$NAME" "$LOG/receipts" "$NAME"
weights="$LOG/$NAME/weights.json"
live="$LOG/live-$NAME"
mkdir -p "$live/native" "$live/brief"
"$PT" -B training/sampler.py compare "$LOG/panel" "$TOK" "$LOG" "$NAME" --only sampler --execute
python training/trio_probe_v29.py "$DATA" "$LOG/panel" "$live/full" \
  --weights "$weights" --tokenizer "$TOK" --python "$PT" --task C --execute
python training/trio_probe_v29.py "$DATA" "$LOG/panel" "$live/bearing" \
  --weights "$weights" --tokenizer "$TOK" --python "$PT" --task B --execute
python training/live_ab_v25.py "$DATA" "$live/ab" "$weights" "$TOK" "$PT" --version 31 --execute
for i in 0 1 2 3; do
  python training/brief_sdk_v21.py "$DATA" "$live/native/v31-$i" "$weights" "$TOK" "$PT" v31 --device "$i" --native --execute
  python training/brief_sdk_v21.py "$DATA" "$live/brief/v31-$i" "$weights" "$TOK" "$PT" v31 --device "$i" --execute
done
python training/trio_audit_v31.py "$LOG" "$PRIOR" "$REFERENCE" "$ORACLE" "$B_INPUT" "$NAME" > "$LOG/audit.json"
python training/trio_trace_v31.py "$DATA" "$REFERENCE/ab" --version 30 > "$LOG/b-reference.json"
python training/trio_trace_v31.py "$DATA" "$live/ab" --version 31 > "$LOG/b-trace.json"
```

## 读数边界

- 除开发提示外，每组完整回放含 104 次调用。A、B 各 10 轮，C 的四个训练设备分别保留一台，在原始和附加说明下各 10 轮，B 与 C 另做两种提示下的完整来源启动。每次真实采样使用温度 0、top_p 1、关闭思考。C 和 B 重试的最大输出为 10 token，A 和 B 常规请求为 40 token。合成说明仅用于测试提示敏感性。
- B 公开训练末 390 条分五段，每段预测 78 条，之后释放 62 条训练行、16 条验收行。检查点复测使用既有真实返回，在每条请求与原记录一致后重放，逐轮复核检查点和采纳状态，并逐段核对预测摘要。所有更新完成后才用各阶段检查点回看历史样本。前向 RMSE 来自各阶段当时尚未释放的样本。最终回看含曾参与拟合的数据，应单独解读。
- A 对比采样请求、动作、采用结果、模型摘要和 475 条分批预测。C 逐次比对请求、动作、采用结果、检查点，逐折比较各阶段和最终指标。以上仅说明指定轨迹上的行为。共享权重改变后，尚未观察到的其他提示不保证输出完全相同。
- 开发标签命中率按所选动作与标签是否一致计算。同一提示下的风险取算术均值，选择器、保留父件和事后选优使用同一组候选。开发提示的选择不会递推到其他提示。不能据此替代真实回放或正式得分。
