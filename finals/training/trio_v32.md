# lora_ver32 共享选择器训练与回放

使用 [C 监督构造](trio_panel_v32.py)、[共享 SFT](sampler.py)、[私有回执核对](trio_audit_v32.py) 和 [执行脚本](trio_v32.sh)。脚本不会启动正式评测。命令中的所有数据、权重回执和实验目录都存放在公开检出之外。

## 训练数据和决策空间

- A、B 沿用 [ver31 发布训练](../records/lv31-abc-review-r16-e5-s3030.md) 的 13 和 69 条训练提示以及全部开发提示。[上一版训练说明](trio_v31.md)包含来源和构造方法。脚本固定检查 ver31 原始面板摘要、打包版本以及提示内容。默认每遍抽取 129 条 C 训练提示，保留 A、B 训练行在每遍打乱前的位置。共享模型的实际判断仍可能变化，因此逐轮核对 A、B。
- C 仅从 v4 公开训练文件构造监督。先独立完成一次新旧候选的 Oracle 对比。监督构造检查 Oracle 的代码包及训练文件摘要，留存该报告的摘要。具体标签由下述训练集内实验重新生成。官方公开验证文件只在独立对照与 SDK 回放中用于候选验收。
- 在冷启动时，目标设备的标签和轨迹位置不可见。依次留出四台训练设备中的一台，其余三台从头拟合相同起点和各个冷启动候选。每台设备的第一批风险按以下四类均方误差等权合并。一类为连续早、中、晚三个 25 条窗口各自的前五条，一类为全程等距的前五条，一类为 24 个随机区间抽样的前五条，一类为所有连续五条的滑动窗口。重复窗口不增加独立设备数。
- 只有来源设备状态进入启动提示。三台来源时，把单台留出误差向四折合并均方误差收缩，单台占三分之一。全量来源的启动提示采用四折合并风险，不使用验证标签。构造移除失败选项后的重试提示，一并检查完整菜单和目标合法性。
- 更新实验覆盖单设备和两台设备混合的十种留出组合。其余来源设备再分拟合与验收两份。先用已胜过初始网络且通过内部验收的 lifetime 或 dynamic 生成父模型。按 9 类日程逐批释放，每批仅将已预测的四条加入训练，另一条加入验收。被拒绝后未消耗的训练行继续保留。训练面板每组日程做三次，留出含第 4 台设备的更新提示作为开发诊断，每个日程做一次。这个划分用于新的提示状态，不构成完全陌生设备上的独立泛化检验。
- 同一父模型上拟合每个合法动作。用提交包中的验收逻辑决定每个候选在通过或拒绝后实际部署的读数。预测未释放的后续各批，各批均方误差权重依次减半，另加最坏单批相较保留父模型的正向损失差乘 0.20。未来误差仅用于离线标签，不进入提示、验收或下一步父模型。实际推进按事先指定的 lifetime + carry、lifetime + joint、dynamic + joint 三种路径轮换。只有被拒的尝试会产生更新重试提示。
- 对相同提示聚合风险，若较保留父模型的误差改善不足 1%，标签取 hold。更新训练中只取优于次优动作且非并列的状态。按胜出标签、重试与来源分层，在各来源内优先取相对优势较大者。carry 和 joint 的默认抽样权重为 0.60 与 0.40，另给 offset 和 hold 各 0.16，重试权重再乘 0.15。抽样权重只影响已有胜出状态的代表性。开发提示不参与抽样。
- 从 Qwen/Qwen3.5-4B 基础模型新建适配器，按种子加遍号打乱。按 C 训练提示摘要为约四分之一的提示添加固定合成运维上下文，监督掩码只覆盖方法英文名和结束标记。保留逐步损失、令牌计数和真实持久化回执。

## 三次独立训练

每次都先构建对应的 ZIP 和同父候选对照，重建监督并按字节核对，再从基础模型新建适配器。三次均使用初始学习率 0.0001、秩 16、批大小 43、5 遍、种子 3030。行数和训练日志以各次记录为准。

| 代码 | NAME | CARRY_SHARE | 差异 |
|---|---|---:|---|
| rc7 | [lv32-abc-life-r16-e5-s3030](../records/lv32-abc-life-r16-e5-s3030.md) | 0.60 | 动态寿命与学生模型 |
| rc8 | [lv32-abc-carry-r16-e5-s3030](../records/lv32-abc-carry-r16-e5-s3030.md) | 0.80 | C 的历史投影复用，调整已有获胜状态的训练抽样 |
| rc9 | [lv32-abc-frontier-r16-e5-s3030](../records/lv32-abc-frontier-r16-e5-s3030.md) | 0.80 | 增加可独立否决的寿命上界 |

复现实验对照时，从仓库的 finals 执行下方命令，OUT 指向仓库外的空目录。进入对应的 rc7/finals 或 rc8/finals 继续执行。rc9 使用正式检出。各自的 LOG、ORACLE 均须分开。开发提示数值随验收结果变化，不强求逐行相同。

```bash
python training/rebuild_candidates_v32.py rc7 "$OUT/rc7"
python training/rebuild_candidates_v32.py rc8 "$OUT/rc8"
```

## 环境与复现

在仓库的 finals 目录执行。SDK 使用 Python 3.11、NumPy 1.26.4 和 contest-harness 1.0.10，另一个 Python 3.12 环境使用 PyTRiO 0.2.10、tokenizers 0.23.3 和 Jinja2 3.1.6。

| 环境变量 | 用途 |
|---|---|
| DATA | 公开 v4 数据根目录 |
| PT、TOK | 已登录 PyTRiO 的 Python 和对应的 Qwen 分词器目录 |
| V31D3 | ver31 发布训练目录，含 panel 和 live-lv31-abc-review-r16-e5-s3030 |
| ORACLE | 预先生成的 C 对照 JSON，archive 为 ver32 ZIP 摘要，source 为训练文件摘要 |
| LOG、NAME | 新的私有实验目录与唯一的训练编号，先创建 LOG 的上层目录 |
| RANK、EPOCHS、BATCH、SEED、LR | 默认 16、5、43、3030、0.0001，各次采用相应训练记录值 |
| DATA_SEED、DRAWS、C_DRAWS、CARRY_SHARE | 默认 3030、3、129、0.60，用于监督抽样 |

路径使用绝对路径。先完成打包、候选上限实验与离线核验。prepare 只构造训练提示和核对分词，rebuild 重新生成并逐字节比较面板、对照轨迹和摘要。

```bash
set -eu
umask 077
export DATA PT TOK V31D3 ORACLE LOG NAME CARRY_SHARE
: "${CARRY_SHARE:?set CARRY_SHARE for the selected candidate}"
python package.py lora_ver31
python package.py lora_ver32
python training/lifetime_oracle_v32.py "$DATA" "$ORACLE"
bash training/trio_v32.sh prepare
bash training/trio_v32.sh rebuild
```

以下命令调用付费训练及推理。execute 创建新权重、登记持久化回执、回放并核对。assess 用于权重已经保存后单独启动评估。audit 只读现有回执并重新生成核对报告。

```bash
bash training/trio_v32.sh execute
```

## 回放和核对

1. 真实采样逐条覆盖开发提示，核对模型、目标、提示摘要和回执编号。对 C 区分完整更新菜单和失败重试菜单，分别给出动作分布与选中、保留、最优的风险。风险考虑多个后续批次及验收，不能当成实际 RMSE。
2. 对 B、C 全量公开起点各做两次独立的首次决策，分别使用原生提示和合成运维说明。A、B 另做各 10 轮 SDK 真实回放，检查训练与验证文件、调用、动作、采用、检查点和逐批预测哈希。B 用保存的同一组模型回复重建检查点，另计前向误差与最终回看。
3. C 分别以原生提示和合成运维说明做四折等距回放，每折 10 轮。与 ver31 配对核对来源、初始父模型及释放节奏。每次只执行模型选择的一个分支。用 SDK 的逐条预测入口测量误差，另行对照批量教师输出。scores.jsonl 和 last.jsonl 的 rmse 为真实入口结果，teacher_rmse 为同一检查点的批量模型结果，online.jsonl 记录读数差和回执摘要。prediction_cpu 仅含该轮 SDK 预测调用。
4. audit.json 汇总训练与评估，b-trace.json 记录 B 的回看矩阵。保留训练原始回执、模型链接和公开记录对应关系，不发布训练数据、私有路径或权重。全部离线结果仅供审核与比较，不代表正式评分。

## 连续起点实采样

[连续起点脚本](trio_stress_v32.py)单独覆盖 early、middle、late。每个起点留出四台设备，各 10 轮，共 120 次付费调用。与原生等距回放共享发布包、权重与释放规律。每个进程只跑一个版本和一台设备。默认 4 路并行。去掉 --execute 可核对已完成的报告，不启动任何调用。

下列 CONTROL 是三个新对照目录的共同前缀。先用脚本固定 ver31 的 dynamic 和 joint，再用真实 ver32 Sampler。若已保留相同分折的 ver31 对照，可直接提供目录前缀。比较包含模型算法和选择器两方面的差异。只需 ver32 结果时可省略 --control。

```bash
for schedule in early middle late; do
  python training/replay_c_v23.py "$DATA" "$CONTROL$schedule" "$schedule" --versions v31 --action A6
done
python training/trio_stress_v32.py "$DATA" "$LOG" "$NAME" "$TOK" "$PT" --control "$CONTROL" --execute
```

完整结果在 `$LOG/stress-$NAME/summary.json`，按起点分别报告阶段 RMSE、带符号偏差、最大误差阶段、真实动作、回退、CPU 与 Token。不同起点复用相同四台设备，不将 12 条轨迹解释为 12 台独立设备。
