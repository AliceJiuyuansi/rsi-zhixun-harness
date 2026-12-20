# lora_ver34 复现手册

[工业模型、选择器与已知限制](../records/lora_ver34.md) · [同父标签生成](panel_v34.py) · [逐步审计](audit_policy_v34.py)

### 复现顺序

从 finals 目录运行。比赛环境使用 Python 3.11、NumPy 1.26.4 和 contest-harness 1.0.10。DATA 指向官方 v4 数据，OUT 为仓库外的私有新目录。AB32 是[上一轮共享训练](trio_v32.md)中 d3 的 meta.json，脚本检查整个面板的 SHA-256 后只导入 A 和 B。当前 C 的监督不使用旧版 C 标签。

```bash
set -eu
umask 077
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$OUT"
python package.py all
(cd dist && sha256sum -c ../SHA256SUMS)
python check_inputs.py "$DATA" "$CHECKPOINTS"
python test_engine_v34.py
python test_renew_v34.py
python test_v34.py
python training/engine_search_v34.py "$DATA" "$OUT/cold"
python training/renew_search_v34.py "$DATA" "$OUT/renew.json"
python training/bench_random_v34.py "$DATA" "$OUT/base" --make-baseline --workers 4
for key in lifetime health curve robust; do
    python training/bench_random_v34.py "$DATA" "$OUT/$key" --reference "$OUT/base" --initial "$key" --update pace --workers 4
done
python training/probe_full_v34.py "$DATA" "$OUT/fixed"
python training/panel_v34.py "$DATA" "$AB32" "$OUT/panel" --workers 16
python training/teacher_v34.py "$OUT/panel" "$OUT/group340" --count 340
python training/teacher_v34.py "$OUT/panel" "$OUT/groupstable" --count 340 --stable
python training/tree_v34.py "$OUT/panel" "$OUT/tree300" --count 300 --power 1 --depth 4 --leaf 85
python training/tree_v34.py "$OUT/panel" "$OUT/tree400"
python training/cohort_v34.py "$OUT/panel" "$OUT/cohort1"
python training/cohort_v34.py "$OUT/panel" "$OUT/cohort2" --power 2 --seed 3429
python training/cohort_v34.py "$OUT/panel" "$OUT/stable1" --stable
python training/cohort_v34.py "$OUT/panel" "$OUT/stable2" --stable --power 2 --seed 3429
python training/cohort_v34.py "$OUT/panel" "$OUT/relative1" --stable --relative
python training/cohort_v34.py "$OUT/panel" "$OUT/scale" --stable --full --repeats 12
```

### 决策样本

- 仅从 C 的公开训练文件取四条寿命轨迹。每次留出一条，另外三条保持端点并从内部抽取 8%、12%、16% 或 20% 作为折内验收。每台目标设备使用 20 个分割，每个分割 16 条按寿命顺序排列的轨迹，覆盖连续、局部不规则及跨寿命采样。每条轨迹 5 批，每批 5 条，释放后 4 条进入训练、1 条进入验收。
- 在未接触目标设备数据时，四个起始动作先与同一个官方配置的从零训练起点比较，拒绝按保留父件计。标签聚合 16 个窗口起点、连续开头及等距开头的均方误差。目标设备信息不进入首轮提示。轨迹按预先轮换的候选滚动，未来误差不决定下一次使用哪个父件。
- 每个更新点，6 个动作在相同父件上独立训练，经实际验证与前向安全检查后与主动保留比较。对尚未释放的批次分别计算 MSE，按 0.37 的等比权重计算均值，取 85% 加权均值和 15% 最差单批 MSE 之和的平方根。完全相同的误差优先保留父件。对真实失败同时生成去掉失败项、附上审核信息的重试提示。
- 数据库共 5,120 个更新点，产生 30,720 次更新候选拟合。80 次初始对照另外拟合 320 个冷启动候选。两条完全相同的提示和风险去重。第 4 台只作开发集的目标设备，也会在其他折参与来源训练。设备重复使用，结果不足以证明对新设备的泛化。
- 每遍直接监督的 C 提示有 3,400 种，含 60 条首轮、2,857 条常规更新、482 条重试、1 条固定保留。首轮和固定保留各重复 6 次，A/B 旧训练行各重复 16 次，一共 5,017 行。开发集 150 行在各组一致。约四分之一的 C 训练消息会附带合成运维背景，只监督英文方法名和结束标记。
- 另三种监督方式都从这 3,400 条训练状态归纳。group 按前序、磨损、偏差、跨度和重试菜单分组，对每个动作的相对误差加平滑。tree 按合法菜单拟合浅层决策树，逐次按两侧可实现的最低合计损失选择分裂点。cohort 按可见的前序、偏差方向和菜单聚合风险，分别比较风险均值和风险均方根。B 在校准组中提高原有 track 训练行的频率，保留原标签。stable 组的完整 B 更新菜单只回放 track 原先胜出的训练行，重试与保留样本按原规则处理。relative 组另将 C 首轮目标改为相对最优动作的归一化差。scale 组保留所有 3,400 种 C 状态，用分组风险重标。其余教师组拟合后抽取部分状态让 Qwen 学习，部署时不额外运行教师。精确配置和数据摘要见各权重记录。

### 真实权重验证

PT 是装有 PyTRiO、tokenizers 和 Jinja2 的解释器，TOK 是 Qwen3.5-4B 分词器目录。PANEL、NAME、RANK、EPOCHS、BATCH、LR、SEED 对应每份实验记录。用私有路径传入已核对的历史 A/B 与 C 回执 REFAB 和 REF33。DEVAB 指向上一轮 d3 开发集的 sampler.jsonl。下面带 --execute 或 --execute-pairs 的命令会产生实际平台用量。新权重从基础模型独立训练。

```bash
export DATA PT TOK REFAB REF33
"$PT" training/sampler.py train "$PANEL" "$TOK" "$OUT/trio" "$NAME" --rank "$RANK" --epochs "$EPOCHS" --batch "$BATCH" --lr "$LR" --seed "$SEED" --execute
export WEIGHTS="$OUT/trio/$NAME/weights.json"
export RUN="$OUT/trio/$NAME"
"$PT" training/sampler.py compare "$PANEL" "$TOK" "$OUT/trio" "$NAME" --only sampler --execute
"$PT" training/audit_policy_v34.py "$PANEL" "$RUN" "$TOK" --source-panel "$OUT/panel" --ab-reference "$DEVAB" --pair-log "$RUN/control-pairs.jsonl" --execute-pairs
python training/probe_full_v34.py "$DATA" "$OUT/full-$NAME" --weights "$WEIGHTS" --tokenizer "$TOK" --python "$PT" --execute --brief
python training/bench_random_v34.py "$DATA" "$OUT/random-$NAME" --reference "$OUT/base" --workers 4 --weights "$WEIGHTS" --tokenizer "$TOK" --python "$PT" --execute
OUT="$OUT/live/$NAME" bash training/eval_live_v34.sh smoke --execute
OUT="$OUT/live/$NAME" bash training/eval_live_v34.sh all --execute
```

分组重放的 100 次初筛包含 A/B 各 10 次和 C 原始、背景提示各 40 次。扩大至 220 次时复用经核验的初筛回执，新增 C 早、中、晚各 40 次。主表去除重复背景，合并等距、连续早、中、晚四个窗口。任一回执缺失、提示摘要不符或 A/B 的动作、采用、模型摘要和阶段预测不一致均需单独复核。开发提示上的单步代价和十轮闭环误差分别报告。
