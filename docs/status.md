# 项目进度快照

## 2026-12-20 · lora_ver30

- A 沿用 ver29 的分类器和菜单。B 在 20,480 点振动输入上分批提取特征，命中完整前缀时复用历史投影。固定相同动作时十轮含 SDK 复核从 25.60 降至 20.90 CPU 秒。按两版选择器各自的真实回答重放，包含一次额外拟合，十轮中位数从 23.24 降至 20.45 CPU 秒。单条预测基本持平。
- C 先核对六种初始动作的 96 个误差，再引入工况平衡、变化率和延迟响应。固定动作的四台设备等距 S1 RMSE 从 2.992 降至 2.133，更新后 S2 至 S5 持平。随机窗口平均改善较小，主组最差窗口和整条独立验证有轻微退步。C 增加计算，平台资源分和正式 G 未知。
- [发布选择器](../finals/records/lv30-abc-focus-r16-e5-s3030.md)在四折中都选用新的 dynamic，A 和 B 共 865 条预测与 ver29 相同。完整更新菜单 144 次全选 joint，尚未学会主动切换。
- [实验报告](../finals/records/lora_ver30.md)区分固定动作与真实采样。[复现步骤](../finals/training/README.md#lora_ver30)包含 B 计时、C 辨识消融、[三次独立训练](../finals/training/trio_v30.md)及限制。41 个旧包保持原摘要，42 个包共通过 126 项 v4 接口预检及 30 份测试脚本。

## 2026-12-20 · lora_ver29

- C 从单次飞行的爬升和下降方向估计多维健康状态，短期寿命预测在长期时钟验收之后单独审核。先逐台留出比较上限，再用反事实结果[重新训练 LoRA](../finals/records/lv29-abc-bridge-r16-e5-s2929.md)。A、B 工业算法和动作菜单不变。
- [配对报告](../finals/records/lora_ver29.md)中，等距起点按 ver28 的原生动作 A7 对照 ver29 的 A3，S1 RMSE 从 3.7072 降到 2.9917，S2 从 2.9679 降到 2.8993，后三段与最终回看持平。随机单设备 S4 略差，混流收益很小，公开验证前段改善但整体退步。没有正式成绩。
- [复现步骤](../finals/training/README.md#lora_ver29)包含两种方向扰动、动态消融和四个新增种子。旧版 40 个 ZIP 摘要不变，合计 41 个包、123 项 v4 接口预检和 28 个测试脚本通过。

## 2026-12-20 · lora_ver28

- 仅改 C，冷启动阶段对可能高估的预测做有界下调。选择首次设备更新时保留 ver27 的对照，再与实际预测复核。A、B 和 ver25 微调权重保持不变。
- [配对报告](../finals/records/lora_ver28.md)中，随机单设备 S1 的 A5 RMSE 从 5.7864 到 5.7249，A7 从 6.0147 到 5.9353。八组固定窗口的后四段和最终回看不变。混合设备的负偏差加深，部分回放延迟采用。没有本版正式成绩。
- 40 个发布包重建，120 组预检和 27 份测试脚本通过。原始微调与[复现步骤](../finals/training/README.md#lora_ver28)分别留档。

## 2026-12-19 · lora_ver27

- 只改 C。在陌生工况下，用冻结起点、健康区间偏差与退化曲线估计冷启动修正，保持长期拟合输入不变。首次采用长期预测需与两份参照比较。继续使用 [ver25 微调权重](../finals/records/lv25-abc-types-r16-e5-s2525.md)。
- [公开实验](../finals/records/lora_ver27.md)中，A5 等距 S1 在四台留出设备上从 3.632 降至 3.608，在公开验证设备的五条等距起点样本上从 2.627 降至 2.007。固定窗口 S2 至 S5 保持一致。随机混流有局部退步。没有本版正式成绩。
- A、B 在相同采样回复下的预测和决策一致。39 个现场赛包保留可复核的 [SHA-256](../finals/SHA256SUMS)，其中 38 个原包的摘要未变。

## 2026-12-19 · 现场赛目录整理

- 增加[源码、实验、版本和发布包索引](../finals/README.md#现场赛目录速查)，统一当前版本说明与构建示例。版本标签和 ZIP 保持不变。

## 2026-12-19 · lora_ver26

- 仅更新 C，A、B 与 ver25 在相同回复下的 865 条预测和决策一致。沿用 [ver25 微调权重](../finals/records/lv25-abc-types-r16-e5-s2525.md)。历史 37 个 ZIP 保留原校验值。
- [实验报告](../finals/records/lora_ver26.md)记录了官方起点消融、真实采样和随机窗口结果。原提示下四折合并 RMSE 由 2.571 降至 2.313，S4、S5 持平。新增单设备窗口的 S1 略差。尚无本版正式成绩。

## 2026-12-19 · lora_ver25

- C 先估计运行工况和寿命类型，再决定采用何种群体先验或独立退化状态。拒绝候选不消耗新训练数据。A 仅在已验证满分且数据只追加时缩减工作量，B 算法不变。保留 36 个历史包。
- [版本对照与局限](../finals/records/lora_ver25.md)和[新 LoRA 回执](../finals/records/lv25-abc-types-r16-e5-s2525.md)。这是公开数据开发结果，正式提交由队员操作。

## 2026-12-19 · lora_ver24

- C 改为工况校正后的磨损反演与设备状态更新。新增两套独立 LoRA，推荐 [clock 训练记录](../finals/records/lv24-abc-clock-r16-e4-s1224.md)。A、B 的算法和协议不变。保留 35 个历史源码包。
- [四折 SDK 回放](../finals/records/lora_ver24.md)中，冻结群体预测与更新后合并 RMSE 分别为 3.774 和 3.608。收益在后三段，早期和最差设备仍是风险。尚未提交正式评测。

## 2026-12-19 · lora_ver23

- 仅修改 C。保留 ver22 和之前全部制品。沿用[持久化选择器](../finals/records/lv20-abc-life-r16-e3-s1220.md)，不重新训练。A、B 各十轮和 865 条预测核对一致。
- 决策记录 · 早期改用按训练寿命跨度归一化的曲线辅助判断。新增比例校准只在留一误差改善和双重审核通过时启用。无条件切回起点和广泛下调均在开发样本上引入较大误差。详见[实现约定](04_工程架构与规范.md)。
- [配对实验](../finals/records/lora_ver23.md)中四折真实 LoRA 等距首段和最差阶段改善，第二段持平，部分设备和变起点后段有退步。各项结果只覆盖公开数据。正式提交由队员自行操作。

## 2026-12-19 · lora_ver22

- 保留 33 个历史包。沿用 [ver20 的权重](../finals/records/lv20-abc-life-r16-e3-s1220.md)。[实验报告](../finals/records/lora_ver22.md)分别记录单设备冻结、双设备留出、顺序更新和真实采样。
- C 在同一条飞行上用两类训练设备估计识别寿命平台。当可用训练设备少于三台时，保留原有冷启动读出。首次校准仅对训练样本证实的停滞区间加强短期修正。B 重试只用一个候选名。详见[工程约定](04_工程架构与规范.md)。
- 单设备寿命早期误差下降。训练设备数量有限，直接回放与留出结果存在差异。按版本、权重和原记录成套发布，由队员自行正式提交。

## 2026-12-19 · lora_ver21

- 以 [ver20 的现有权重](../finals/records/lv20-abc-life-r16-e3-s1220.md)隔离算法和决策协议的影响。保留旧 32 份制品。公开数据实验和真实采样回执的汇总见[实验报告](../finals/records/lora_ver21.md)。
- 决策记录 · 评估直接切换曲线和按偏差选取曲线两种方案。直接切换在稀疏回放中扩大了中段误差。保守动作采用训练残差判据，融合动作直接进行跨设备校准。只有通过验收的候选进入下一阶段。
- [投影与审核契约](04_工程架构与规范.md)已更新。额外说明影响模型动作，需同时报告真实选择、固定动作及故障注入结果。随机区间与规则采样结论存在差异，单设备首段和最差段仍有风险。尚未提交本版正式评测。

## 2026-12-19 · lora_ver20

- [配对结果和局限](../finals/records/lora_ver20.md)覆盖切换起点、非均匀采样、单步候选上限和真实 SDK 回放。保留旧 31 份 ZIP。
- [LoRA 训练记录](../finals/records/lv20-abc-life-r16-e3-s1220.md)对应新的两窗口标签和提示。使用时一并切换源码包、持久化权重及训练记录。

## 2026-12-19 · lora_ver19

- [实验记录](../finals/records/lora_ver19.md)区分固定动作回放、真实权重决策与资源测量。C 增加飞行时序响应、退化分型与单次读出校正。
- [新 LoRA 训练记录](../finals/records/lv19-abc-gate-r16-e3-s1219.md)对应本版的精简决策协议。保留 30 份旧包。

## 2026-12-18 · lora_ver18

- [实验与限制](../finals/records/lora_ver18.md)记录了 C 分设备留出、两组真实微调权重的表现、B 的单条预测开销与数值一致性。
- [发布微调记录](../finals/records/lv18-abc-cohort-r16-e2-s1218.md)与[研究对照](../finals/records/lv18-abc-fleet-r16-e2-s1118.md)分别留档。旧 29 份 ZIP 摘要不变。

## 2026-12-18 · lora_ver17

- [C 冷启动和后续阶段对照](../finals/records/lora_ver17.md)。固定动作下，420 条配对轨迹首段 RMSE 从 6.601 降到 6.293，最大单段误差从 15.903 降到 14.769。部分设备和第四段仍有回退。
- [单候选名 LoRA](../finals/records/lv17-abc-guard-r16-e2-s1017.md) 配合新提示使用。A 支持部分验证集缺类，B 工业模型不变。已有 28 个 ZIP 的内容未变。

## 2026-12-18 · lora_ver16

- [早期寿命和最差阶段对照](../finals/records/lora_ver16.md)。高寿命区结合工况残差和温度校准，更新时只训练选定分支，分档检查可接受强度。
- [风险加权微调记录](../finals/records/lv16-abc-risk-r16-e2-s917.md)。A 复用输入特征，B 保持原算法，C 在主对照的五段均值都有改善。部分单条轨迹仍退步。正式效果待测，保留此前 27 包。

## 2026-12-18 · lora_ver15

- [跨阶段验收与主动保留](../finals/records/lora_ver15.md)。用当批新增训练投影估计误差方向，单独记录主动保留、当轮验证拒绝、前推风险和宿主回执不一致。
- 沿用 ver14 的 Shield。发布保留旧 26 个构建包。正式效果待测。

## 2026-12-18 · lora_ver14

- [训练、决策和实际采纳结果](../finals/records/lora_ver14.md)。按同一套 v4 菜单比较基础模型、旧适配器和四组重新训练的权重。保留旧 25 份包。
- C 有足够新增训练数据时增加两种校正方式。B、C 重试提示增加历史与新增验证误差的相对变化。每轮只拟合所选分支。正式效果待测。

## 2026-12-18 · lora_ver13

- [C 的首段迁移校正与后续残差实验](../finals/records/lora_ver13.md)。同父模型分支比较、2×2 消融、五种起点和完整轨迹复核。A、B 保持 ver12 算法。保留原 24 份包。
- 继续使用 lv4。多个起点合并后早期误差下降，公开验证初始误差略升，正式效果待测。

## 2026-12-18 · lora_ver12

- [C 初始预测及增量实验](../finals/records/lora_ver12.md)。按温度和气路分歧选择修正方向，增量允许有条件地扩大下调。新增五种起点的逐机评估和配对汇总脚本。
- B、C 再次决策时恢复同一批训练证据，精简提示，每轮真实调用一次。保留原有 23 个制品。正式成绩尚未验证。

## 2026-12-18 · lora_ver11

- [B 批次寿命预测和 C 高估保护](../finals/records/lora_ver11.md)。跟踪 ver10 的决策分叉，比较不同权重和固定动作，增加 B 滚动回放及 C 扰动检查。保留 ver10 和之前各版本。
- 继续使用 lv4 持久化权重。A 的策略保持不变。未提交正式测评。

## 2026-12-18 · lora_ver10

- [C 前两段与微调对照](../finals/records/lora_ver10.md)。保留原始气路投影，在冷启动时估计健康阶段寿命，收到新训练行后按寿命跨度和工况进行局部预测。
- 验证稀疏、全长及抽样扰动下的逐机留出。新增 C 反事实训练与配对评估脚本。原 21 份制品的散列保持不变。

## 2026-12-18 · lora_ver9

- [架构、实验与风险](../finals/records/lora_ver9.md)。A 做增益压力测试，B 保留长期偏差，C 按训练分布和局部寿命校正。决策使用方法名，保留原始选择和内部编号映射。复用 lv4，未提交正式评测。
- main 可按原校验值构建此前 14 个版本及 6 个 lab60 版本。21 个包按 v4 复核。此前的 [lora_ver8 记录](../finals/records/lora_ver8.md) 已保留。

## 2026-12-18 · lora_ver7

- 延续 A、B 和原 Sampler。C 调整温度核、网络续训和新增样本校正，用五阶段回放比较改动，并保留不利结果。参见[实验记录](../finals/records/lora_ver7.md)。
- 通过 v4 入口、重载、缓存、校正边界和训练集隔离检查，保留此前 12 个 ZIP 的 SHA-256。

## 2026-12-18 · lora_ver6

- 保留 A 的特征和决策，新增 B 强冲击修正、C 双温度估计及两任务的跨轮局部校正。每轮最多训练一组参数。
- [实验记录](../finals/records/lora_ver6.md)区分公开验证、训练集内回放和真实模型推理。未提交正式评测。
- 12 个版本通过 SDK 打包校验，原 11 包 SHA-256 保持不变。新增重排、增量、过期缓存和解码一致性检查。

## 2026-12-17 · lora_ver5

- 新增 A、B 频带模型和 C 工况修正后的非线性寿命估计。每轮由模型从合法配置中选择，至多拟合一个分支。验收同时检查总体指标和最差分组，保留原有平台回执检查。
- [公开数据对照与限制](../finals/records/lora_ver5.md)记录了相同起点下的两轮结果、决策与资源使用。本版复用已经登记的微调权重，未重新进行大模型训练。尚无正式评测成绩。
- 11 个版本通过 SDK 打包校验，旧 10 包校验值未变。新增跨轮状态、候选重载与输入一致性检查。

## 2026-12-17 · lora_ver4

- C 的候选新增原始采样、低学习率和按偏差方向选取训练样本的方法。在同父连续失败时轮换候选，跨阶段摘要保留相对结果。A、B 的候选规则保持不变。
- 新 ZIP 通过 SDK 格式检查、三任务输入抽查、四项策略测试及两轮 C 脚本决策接入检查。前九个版本重新打包后校验值不变。以上均非正式评测。
- [训练流程](../finals/training/README.md)提供公开训练集内部配对、监督微调、持久化权重核对和训练记录生成。当前面板为 95 条训练、16 条留出，父件种子分离。已完成 PyTRiO 36 次更新、持久化检查点核对及 32 次配对推理，详见[脱敏回执摘要](../finals/records/lv4-abc-cmix-r16-e3-s417-01.md)。留出动作命中 5/16 → 10/16，A 的单轮 Macro-F1 增量回退，B 持平，C 改善。尚未进行本版正式评测。

## 2026-12-17 · 总决赛接口同步

- [现场赛目录](../finals/README.md)加入 lora_ver3_2、原始 Qwen Harness 和历史策略，共 9 个可构建版本。原始包与旧数据另行归档。
- 9 个包通过 SDK 1.0.10 格式验证。每包每任务抽取 12 条训练和 12 条验证记录，27 组读取和预测检查均通过。主版本与 Qwen 对照包另核对了各 3056 条公开验证预测。未执行训练或正式评测。
- 决策记录：所有版本共用 v4 解码，保留策略区别。v3 和 v3_1 更新后内容相同。详见[校验清单](../finals/SHA256SUMS)。
- 线上得分及微调贡献尚未验证。以下为历史记录。


<!-- latest-trials -->
A/B/C 按最新交接与正式评测步骤各占三分之一；已测版本继续以 v5 作为整体参考，v6 仅作对照。v7.1 为本地工程修复候选，尚无平台成绩、未启动试运行。详见 [v7.1交付](../reports/v7.1_交付_2026-11-24.md)。
<!-- /latest-trials -->

> 每次会话/每周例会结束更新。最新的在最上面。
> 格式固定，方便 agent 与人快速接手。

## 2026-11-24：v7.1 本地发布安全修复

- 采用新源码包基线，未合入旧cap130/绝对NASA门禁。A沿用v7预算与容差；B/C无固定上限，C工况校准默认启用。
- 修复v7依赖环境开关、Docker却默认0.6的陷阱。预测不随RSI_RELEASE变化；显式校准开关0可关闭新拟合。
- 模型失败/空响应/坏结构降级规则，记录回执状态、finish_reason、字段名和错误类型，不记录异常消息、不伪造成功调用。
- schema3持久化真实行数历史；新增NASA稳定对数求和与B逐轴承观测，不改变选模。早停报告区分保存快照和执行消耗。
- 44项单测、8模块py_compile通过。真实公开A/B/C各3轮新旧对照：检查点/批量预测哈希、晋升序列一致；逐条与批量最大差<1e-12。此为本地替身宿主，不是SDK验收。
- 旧check_guard未通过：输入包缺src.data，F6/F7/healthy报ModuleNotFoundError。没有补造加载器或改断言；.gitignore仅忽略根data，避免忽略src/data，npz权重仍忽略。
- 本机无SDK和Docker daemon；没有远端、平台或SwanLab云端写入。见 `reports/v7.1_交付_2026-11-24.md` 和 `reports/数学分析更新_2026-11-24.md`。

---

## 2026-11-23：P0 源码交付与数学不可行性诊断（并行分支）

- 本地 `fix/cap-nasa-gate`：C24 特征回归按请求 `min(0.9*max(value,0),130)`；服务输出 NASA>1e6 或 >父分 1.2 倍拒绝晋升，另报原始 NASA；schema3 增加 rows/rows_history/data_grew 并兼容 n_train。
- 9 项 LLM 兼容、5 项预测入口、33 项控制器/安全测试全通过，入口 `py_compile` 退出 0；没有新增依赖。真实续训合成接线验证父模型保留、审计、save_state 和 finish，不冒充 SDK 全流程。
- 附件 3 显示 v3 已完成：C MAE 43.787114 / RMSE 62.881078 / NASA 2.440040142e12；A 仍约 0.8674。仓库下面“v3 正在跑”为历史状态。
- 公开 C 基线验证 23,049 行、最大真值 434、9,163 行 >130；原始 NASA 5.8234e9，cap145 后 7.3670e10，指定新策略后 2.3263e11。cap130 与 NASA 1e6 门禁不可行，候选将被冻结；**没有达到平台验收，不建议直接消耗试运行**。
- 附件 2/3 模型裁决各 30/30 unavailable，有效 LLM 覆盖率 0；不能把 A 从 0.8735 降到 0.8674 归因于 LLM。保持 A 代码与 P1 策略不变，后续先做固定预算消融。
- 附件 2 配置的 0 epoch 实为 B 第 4/6/7 轮、C 第 5/6/8/10 轮，共 7/30；“未训练/保留父模型”的页面文案还包含已训练但未晋升情形。
- 阻塞：历史镜像 OCI digest/检查点哈希不可得；新检出缺 SDK，Docker daemon 未运行，尚未做 SDK/容器验收。未推送 PR、上传、试运行或补录 SwanLab。
- 详细交付、风险回退与 PR 描述草案：`reports/P0_交付_2026-11-23.md`；数学专项：`reports/数学建模与优化报告.md`。
  **这两个文件在并行分支 `fix/cap-nasa-gate`，未合并到本仓库**，引用时注意。

---

## 2026-11-24（00:40）：v4/v5 本地审计完成，平台版本已建、未试运行

### 结论

- **A/B 冻结**：A 的 -0.69% 暂按可接受处理，不做 A 预算消融；B 的 251.70 不动。
- **v4**（无上限 + 三项工程修复）与 **v5**（v4 + C 工况校准）都已完成本地全链路验证，
  平台版本 4/5 均 `valid`；**v2 仍是正式候选**。
- 没有消耗新的试运行：trial 已用 3/10，正式评测 0/3。

### C 公开验证（23,049 条，同阶段第 3 轮模型）

| 方案 | MAE | RMSE | NASA |
|---|---:|---:|---:|
| v4 无上限 | 37.856 | 51.691 | 4.321×10⁹ |
| **v5 校准 ±10** | **36.536** | **50.049** | **2.378×10⁹** |
| 变化 | -3.5% | **-3.18%** | **-44.97%** |

- 四个 FD 子集 RMSE 均下降；NASA 在 FD001/FD004 下降、FD002/FD003 略升；
- 训练/验证发动机无交集；校准只用公开训练集、推理只用 NumPy；
- 全量 113,089 行、3 轮 SDK、23,049 条逐条 `predict()` 已验证；隐藏收益未验证。

### 工程修复

| 问题 | 修复 | 验证 |
|---|---|---|
| 特征路径重复编码 | `lru_cache(2048)` + tuple path | 六个文件读取 CPU 23.13→7.56 s（-67.3%），本机复测 23.54→7.94（-66.3%） |
| 历史增益写反 | 用每轮 `configuration.gain` | v3 C 第 1 轮由 -10.701% 修正为 +0.9805%；60 条记录核对 |
| 连续失败不熔断 | 恢复 `kill_state`，成功/失败计数 | 3 次失败后第 4/5 轮零预算；单测 30 项 |

### 平台版本

| 版本 | 镜像 | submission id | 状态 |
|---|---|---|---|
| v4 | `zhixun-rsi-harness:0.4`，archive `47311235…` | `d4ba36296650c173917634d0ab38f105` | valid |
| v5 | `zhixun-rsi-harness:0.5`，archive `938ccaab…` | `5a45bc60cf3f4ea34b35a3fa1f99bd4d` | valid |
| v2 | 正式候选 | `8636a3dcbc…` | valid，已有平台成绩 |

- 容器：`0.4` A 2 轮、`0.5` C 2 轮断网彩排 exit 0；`describe` 均通过；
- 单测 30 项、`check_guard.py` 9/9 PASS；
- 平台文档 `系统说明.md` 已更新到 v4/v5 状态。

### 下一步

1. **先试运行 v4**（1 次）：验证撤销 145 后 C 回到 v2 水平，A/B 不变；
2. **再试运行 v5**（1 次）：只验证 C 校准，比较 MAE/RMSE/NASA/CPU；
3. 若 v5 平台退化，保留 v4/v2；若改善，再把 v5 选为正式候选；
4. 剩余 7 次试运行留给重复/最终确认，正式评测 3 次不动。

---

## 2026-11-23（23:40）：v3 完成，C 的 145 上限被实测证伪

### 平台结果（run `27143ad15abd6f1a4daf998200625545`，submission v3，镜像 0.3）

| 数据集 | v2 | v3 | 变化 |
|---|---:|---:|---:|
| A macro-F1 | 0.8674 | 0.8674 | 0（A/B 与 v2 逐位相同） |
| B MAE / RMSE | 251.70 / 352.08 | 251.70 / 352.08 | 0 |
| C MAE（循环） | 41.12 | **43.79** | +6.5% |
| C RMSE | 56.38 | **62.88** | +11.5% |
| C NASA | 8.85×10¹⁰ | **2.44×10¹²** | **27.6×** |
| 总 epoch | 66 | 66 | 0 |
| 墙钟 / CPU | 3,917 s / 3,044 s | 3,730 s / 3,075 s | -4.8% / +1.0% |

### 结论

- v3 只改了 C 的 `min(value,145)`，A/B 逐位相同，所以 C 的变差可以归因到上限；
- C 的 RUL 真值最大 **542**，公开验证集 **33%** 的样本 >145；上限把真实高 RUL 压成低估，
  NASA 对低估也是 `exp(-d/13)-1`，所以从 8.85×10¹⁰ 变成 2.44×10¹²；
- **145 这个参数被实测证伪，不是“再调大一点”的问题**：v4 直接移除上限；
- 资源没有明显收益（epoch 相同，CPU +1%），说明上限只改变预测，不改变训练。

### 下一步（冻结 A/B，C 先无上限、再校准）

1. **v4：只移除 C 的 145 上限 + 三项工程修复**，A/B 预算保持 v2；
   跑 1 次试运行，预期 A 0.8674、B 251.70、C 回到 41.12/8.85×10¹⁰。
2. **v5：在 v4 上只加 C 工况校准**（±10），A/B 不动；
   跑 1 次，比较 C 的 MAE/RMSE/NASA 和 CPU；隐藏收益未验证，不得直接替换 v2。
3. **A/B 冻结**：不再做 A 预算消融，不用平台次数追 0.006；B 的 251.70 不动。
4. v2 继续作为已有平台成绩的正式候选；v4/v5 只有平台验证后才替换。
5. 剩余 7 次试运行留给重复/最终确认；正式评测 3 次不动。

### 新增事实

- **Q23**：C 的 RUL 真值最大 542（公开训练集），145 上限会切断 33% 的真实高 RUL；
  任何“尾部上限”必须 ≥ 训练集 99.5 分位（419）或直接去掉。

---

## 2026-11-23（22:30）：v2 试运行完成，B 指标减半、资源减半

### 平台结果（run `2b638d5aa090722ebc32e1c3f577e000`，submission v2）

| 数据集 | v1 | v2 | 变化 |
|---|---:|---:|---:|
| A macro-F1 | 0.8735 | 0.8674 | **-0.0060（-0.69%）** |
| A accuracy | 0.8795 | 0.8729 | -0.0065 |
| B MAE（分钟） | 506.67 | **251.70** | **-50.3%** |
| B RMSE | 708.58 | **352.08** | **-50.3%** |
| C MAE / RMSE | 41.12 / 56.38 | 41.12 / 56.38 | 0（同一模型） |
| C NASA | 8.85×10¹⁰ | 8.85×10¹⁰ | 0（0.2 镜像无上限） |
| 总 epoch | 119 | **66** | -44.5% |
| CPU 秒 | 3,229 | 3,044 | -5.7% |
| 墙钟秒 | 8,160 | 3,917 | **-52.0%** |
| training_seconds | 4,471 | 2,016 | **-54.9%** |
| total tokens | 22,366 | 32,087 | +43% |

### 完成

- v2 三题各 10 轮全部完成，`training_complete=true`；
- **B 收益最大**：MAE/RMSE 减半；v2 在 B 第 2/3/8/9 轮拿到正收益，最终选中第 9 轮；
- **A 小幅回落**：总 epoch 28→23，部分新阶段只给 2 epoch；A 的新阶段预算需要调回 3；
- **C 完全没变**：v2 最终仍选第 3 轮模型，停手只省了 23 epoch，没改变产物；
- 停手规则生效：B 第 4/6/7 轮、C 第 5/6/8/10 轮 `epochs=0`（共 7/30 轮）；
- 回放预测省 56 epoch，实际省 53 epoch，基本吻合；
- **模型裁决仍全是 `unavailable`**：`content`/`reasoning_content` 都没有文本，reason 如实写
  “无文本，按规则执行”；没有伪造模型判断，但“自主决策”的展示素材仍不足。

### 进行中

- **v3 试运行**（run `27143ad15abd6f1a4daf998200625545`，submission v3，镜像 0.3）
  已启动，A/B 完成、C 训练中；它带 C 题 145 上限，重点看 NASA 是否下降。

### 下一步

1. 等 v3 报告：重点看 C NASA、B 是否守住 251.70、A 是否回到 0.87 以上；
2. 若 A 仍低于 v1，把 A 的新阶段预算从 2 调回 3（只动 A）；
3. 用 v2 的“B 减半 + 资源减半”做技术报告/视频主线，C 等 v3；
4. 正式评测前再确认版本与记录链接的对应关系。

### 决策日志

| 日期 | 决策 | 理由 | 证据 |
|---|---|---|---|
| 2026-11-23 | 保留 v2 的停手规则，不回退到“每轮都训” | v2 实测省 53 epoch、B MAE 减半；C 没变但也没变差 | `reports/trial_runs.md`、v2 report |
| 2026-11-23 | A 的新阶段预算待 v3 后再调，不立刻改 | v3 已经在跑，先看同一套预算在 0.3 上的 A 结果，避免同时改两个变量 | v3 run `27143ad1…` |

---

## 2026-11-23：v1 试运行复盘 + v2 控制器与第二次提交准备

### 完成

- **读回 v1 试运行报告**（`_state/trial_report_completed.json`）：A/B/C 各 10 轮全部 `finish`
  - A：macro-F1 **0.8735** / accuracy 0.8795，CPU 993 s，wall 2662 s
  - B：MAE **506.67** 分钟 / RMSE 708.58，CPU 368 s，wall 1968 s
  - C：MAE **41.12** 循环 / RMSE 56.38，CPU 1868 s，wall 3530 s
  - 三个待查点：`/data` 按阶段变化（A 8 段 / B 3 段 / C 4 段）、父检查点路径稳定、10 轮都完成
- **定位 v1 四个缺陷**：回归 `best_val` 初值 0；Qwen 回复在 `reasoning_content` 而只读 `content`；
  C 第 4–10 轮 / B 第 3–10 轮候选被拒仍重训；漂移参考不跨轮、预测 JS 恒 0
- **v2 轮次控制器** `src/harness/round_controller.py`：跨轮参考画像、历史回读、模型裁决可读/可收窄、
  相对 gap、停手/探针、相对验收阈值；`harness/contest_submission.py` 接入 Gatekeeper 五件套
- **状态 schema 2**：`profile/baseline_profile/pred_profile`、`best/last/last_gain/stalled`、
  `decisions[≤10]`、`bounds/budget_steps/audit_events`
- **测试**：`tests/test_round_controller.py` 23 项全 PASS
- **彩排**：进程内 A 10 轮、B 3 轮、C 3 轮（含回归路径）、C 全量首轮 45k 行
  （RMSE 52.87→52.00，+1.65%，采纳）；容器内 `--network none` A 3 轮全 exit 0
- **回放**：v1 报告 119 epoch → v2 63 epoch（-47%），估计少 1291 CPU 秒（-40%）；
  A 不省（更新都有收益），B/C 主要省在“被拒还重训”的轮次
- **v2 镜像**：`zhixun-rsi-harness:0.3`（285 MB，tar 64 MB）已构建、断网 describe 通过；
  `dist/zhixun-rsi-harness-0.3.tar` 已导出
- **平台动作**：镜像已上传：v2 初版 archive `88f5afb…`、**v3 最终版** archive
  `880b0fd503abcc04b0d49433c15eeafb`（均 ready）；提交版本 v2（`8636a3d…`）与
  **v3 最终版**（`b318577fbc02cdfeb8504ac94c707c10`）均 `status=valid`。
  v3 = 0.3 镜像 + 含 C 题 145 上限的文档；两个版本都未消耗试运行次数。
  首次校验曾返回 `模型服务暂不可用`，退避约 2 分钟后重试成功。
- **材料**：`reports/技术报告_v2.md`、`reports/来源声明.md`、`docs/演示视频分镜.md`、
  `reports/v2_replay_v1.{md,json}`、`reports/trial_runs.md`、`reports/系统说明.md` 已更新

### 待办（第二次提交）

1. ~~上传 `dist/zhixun-rsi-harness-0.3.tar`~~ ✅（archive `880b0fd…`，ready）
2. ~~新建提交版本~~ ✅（v2 `8636a3d…` 中间版；**v3 `b318577…` 最终版**，均 valid）
3. **选 1 次试运行**（trial 已用 1/10；上传/建版本/校验都不扣次数）→ 看 A/B/C 的
   `decision`、C 是否停止白训、模型裁决是否仍有文本
4. 录演示视频（按 `docs/演示视频分镜.md`，≤5 分钟）
5. 确认试运行报告后再决定「选为正式版本 + 开始正式评测」
   （平台 `#teams` 显示 `formal_limit=3`，与交接单写的 2 次不一致，以平台为准）

### 新增问题 / 事实修正

- **Q21**：C 的 NASA 分数在 v1 报告中为 8.85e10，指数惩罚对严重高估极敏感；
  v2 已对 24 特征回归输出加 145 上限，效果待下一次试运行验证。
- **Q22**：v2 首次校验返回 `模型服务暂不可用，请稍后重试`；退避约 2 分钟后重试成功，
  状态变 `valid`。短时间重复请求会 409 `校验请求过于频繁`，不要连续点。
- 平台 `formal_limit=3`（`formal_remaining=3`），不是交接单里写的 2；试运行 `trial_used=1`。
- 第一次试运行（`41d6c1d6…`）平台侧失败，同版本重跑后完成；失败不占次数。
- **事实修正（SwanLab）**：`x5kz5fn7` 是本地 `simulate_a_rounds.py` 的 **static 模拟**
  （val 0.7140、test_mean 0.399、test_worst 0.185、**0 updates**），不是平台测评；
  `rynlo0ne`（trigger）在 `reports/sim_a_rounds.json` 里同样 **0 updates**。
  因此旧交接单里“trigger 隐藏-like 0.339 / 多训 = 负收益”的结论**没有当前 JSON 支撑**，
  且平台 A 实测 0.8735 说明 batch 3–10 不是可靠的 hidden 代理；v3 已不拿它设计平台预算。

### 下一步

- v2 平台试运行 1 次 → 按报告决定是否调 C 预算 → 正式评测。
- 若模型仍无文本：保持“规则执行 + `model_action=unavailable`”的诚实记录，不伪造裁决。

### 阻塞

- 上传/试运行/正式评测需要人工确认；无技术阻塞。

---

## 2026-11-20（第五段）：平台提交完成，首次试运行已排队

### 完成

- 镜像上传成功（`zhixun-rsi-harness:0.1`，64 MiB）；**提交版本 v1 已校验通过**
- 表单填写：基础模型 **Qwen/Qwen3.5-4B**、训练记录 = SwanLab run `x5kz5fn7`、
  源码 = `github.com/AliceJiuyuansi/rsi-zhixun-harness`（已 public）、PyTRiO key（新建）、
  作品文档 = `reports/系统说明.md`
- **首次试运行已提交**（trial，排在第 4 位；监视脚本 `_state/watch_run.py`，日志 `_state/run_watch.log`）
- SwanLab：项目 `rsi-zhixun` 两条真实 run（static / trigger 十轮模拟，56 条记录已上传）
- 新写 `docs/交接_2026-11-21.md`（明天一页上手）；`reports/系统说明.md`（提交三件套之一）

### 待办（明天从交接单开始）

1. 看试运行报告的 3 件事：每轮 `/data` 行数、父检查点路径、10 轮是否都 finish
2. 按报告调 `decide_training_budget()`
3. 技术报告 ≤10 页 / 演示视频 ≤5 分钟 / 来源声明
4. 确认后再考虑「选为正式版本 + 首次正式评测」（2 次机会）

### 阻塞

- 试运行排队中（平台侧）；正式评测需人工确认

---

## 2026-11-20（第四段）：平台开放、Harness 镜像、A 任务本地闭环

### 平台事实（登录后从页面/SDK 抓到的，可直接当已知条件）

- 平台 `rsi-index.115.zone` 已开放，账号 `Richard1037` 登录成功；队伍 1 支、提交版本 0、评测 0
- **每数据集 10 轮续训**；**试运行 10 次/队**（每次 = 一次完整"训练+评测"= 10 轮，累计不重置）；
  **正式评测 2 次**（第 1 次自助、第 2 次需审批）；上传镜像/新建版本**不扣次数**
- SDK 1.0.4：入口 `python3 /app/harness.py describe|train|predict`；`dataset_key` 只接受 A/B/C；
  `/data`、`/previous`、`/state` 只读，`/workspace` 可写；**每轮必须至少一次真实模型调用**
- 评分：客观 35（平均提升 15 / 最差阶段 5 / 恢复 5 / 稳定性 5 / 资源效率 5），
  专家 65（自主决策 10 / 漂移检测 8 / 安全 6 / 系统 6 / 技术报告 6 / 路线 6 / 受控实验 5 /
  实验记录 5 / 记录分析 5 / 工业约束 4 / 答辩 4），加分 10（扩展数据验证 5 + 技术创新 5）
- 硬要求新增一条：**至少 3 次"读历史—做实验—依据结果决策"的完整记录**

### 完成

- **A 任务数据核对**：`gas+sensor+array+drift+dataset (1)/Dataset/batch{1..10}.dat`
  与官方 `train.jsonl`(445)/`validation.jsonl`(1244) **逐位相同**（maxdiff=0.0），类别映射正确
  → batches 3–10（12,221 条）是合法的"伪隐藏集"，**只许考、不许练**
- **官方基线精确复现**：20 epoch → macro-F1 `0.7140297220788709`（与官方 training.json 16 位一致）
- **漂移曲线**（`reports/gas_baseline_drift.csv`）：batch1 0.956 → batch2 0.714 → batch9 0.185
- **续训适配器** `src/models/official_round.py`：`continue_round()` 从父检查点续训，
  记录父子摘要、逐 epoch 历史；新增**早停 + 最佳快照**
- **策略表** `src/policy/strategy.py`：PSI×掉分 → none / finetune(3/4/5 ep) / reweight，全部过白名单
- **十轮模拟** `scripts/simulate_a_rounds.py`：static 隐藏-like 均值 0.399 / 最差 0.185；
  periodic 验证刷到 0.7255 但隐藏-like 掉到 0.339 → **多训 = 负收益（过拟合旧分布）**
- **Harness 镜像** `zhixun-rsi-harness:0.1`（linux/amd64，285 MB，tar 64 MB）：
  `harness/harness.py` + `harness/contest_submission.py` + `vendor/contest_baselines/`
- **本地彩排** `scripts/test_harness_local.py`：进程内假宿主 + **容器内 `--network none`**
  跑完 describe/train(2 轮)/predict，全部 exit 0；不消耗平台次数
- `scripts/prepare_gas.py` → `data/processed/gas/gas_all.npz` + manifest（可追溯哈希）

### 未完成

- 镜像**未上传**、未跑试运行（会消耗 1/10 次，需本人确认）
- `reports/系统说明.md`、技术报告、演示视频、来源声明未写
- `docs/open_questions.md` Q20（10 轮数据是否变化）待问
- 训练配方（噪声增强 / 权重平均）未实验；`src/harness/loop.py` 的逐 step 内核尚未接进 `contest_submission.py`

### 下一步

1. 上传 tar → 新建提交版本 → **试运行 1 次**（同时验证 Q20）
2. 按试运行报告修 `decide_training_budget`
3. 写系统说明 + 技术报告（用漂移曲线和十轮模拟作图表）

### 阻塞

- 报名/推荐状态（人）；企业赛 PyTRIO 额度

---

## 2026-11-20（第三段）：官方三任务接入路径

### 完成

- 收到官方任务口径：A 气体识别（6 类 / Macro-F1）、B 轴承健康（RUL 分钟 / RMSE+MAE）、
  C 发动机寿命（RUL 循环 / RMSE + NASA 非对称评分）
- `docs/08_三任务落地路径.md`：三任务身份推断（UCI Gas Drift / FEMTO-ST PRONOSTIA / C-MAPSS）、
  复用度对照、看不懂数据时的侦察三步 + 通用特征四族、指标/阈值/loader 改造清单、三天计划
- 新增 Q16–Q19（三选一还是全做、指标口径与单位、公开集划分、能否用公开原版预训练）

### 关键判断

- 系统零重写：换的是**数据加载器 / 指标函数 / 阈值量纲**三样
- B 复用度最高（已有 XJTU-SY 全链路）；A 需 macro-F1；C 需新 loader + 非对称评分
- 阈值必须相对化（`k × std(y)`），否则 0.06 换到"分钟/循环"直接失效

### 下一步

1. 等 Q16 答复确定主线（推荐 B → A → C）
2. 数据到手先跑侦察脚本，不要先建模
3. 指标层加 `metric` 选择器（`macro_f1 / mae / rmse / nasa`），**全部转成越高越好**

---

## 2026-11-20（第二段）：镜像断网跑通 + 五件套 5/5

### 完成

- **Docker 三件套**：`Dockerfile` / `requirements.txt` / `.dockerignore` + `scripts/entrypoint.py`
  （`docker run <image>` 零参数、零网络、恒 exit 0；镜像自带 36 维特征缓存，不挂盘也能跑）
  - `docker pull python:3.11-slim` **直连成功** → registry mirrors 不必配，原来的"拉不到镜像"阻塞解除
  - 镜像 `zhixun-rsi:0.1`：Python 3.11.18 + numpy/sklearn/scipy/pyyaml，565 MB；**不装 swanlab**
  - `docker run --rm --network none` 断网 dry-run：static MAE 0.4364 / trigger 0.1292，
    7 次重训、6 次晋升、0 回滚，退出码 0；带 `-v` 时 `run.log`/`summary.json`/各 run 目录齐全
- **受控 RSI 五件套 5/5**：
  - `src/policy/whitelist.py`（白名单 + 参数范围 + 外部提案解析，永不抛异常）
  - `src/policy/bounds.py`（幅度上限：≤ 上版 2×，最多改 2 个参数）
  - `src/policy/budget.py`（次数上限：终身 12 次 + 窗口 8 次/40 步）
  - `src/harness/killswitch.py`（env / 配置 / STOP 文件 / 超时 / 连续异常，触发即锁死）
  - `src/utils/audit.py`（`<run>/audit.jsonl`，append-only、逐行 flush）
  - 统一闸口 `src/harness/guard.py`：kill-switch → 白名单 → 预算 → 幅度上限 → approve
- **故障注入验收** `scripts/check_guard.py`：9 类（F1 白名单 / F2 坏 JSON / F3 次数 / F4 幅度 /
  F5 kill-switch 多来源 / F6 断流 / F7 连续异常自动锁死 / F8 数据缺失 / 健康跑到尾）全部 PASS
- **回归未变**：4 轴承 × 3 策略 × 2 seed 聚合 static −0.4070 / periodic −0.1451 / trigger −0.1060；
  单流 `xjtu_3_4` trigger：MAE 0.1292、重训 7、晋升 6、回滚 0
- ⚠️ 成本口径提醒：`unit_gain_cost` 是 wall-clock 计时，**机器负载能改变 ±15%**
  （同一矩阵两次跑：periodic 114.1 → 121.9，trigger 174.7 → 178.6；MAE 不动）。
  结论"periodic 更便宜"不变，但最终报告里的成本数字要**空载机器复测**后再定稿。
- `ExternalPolicy`（`policy.type: external`）：LLM/外部 proposer 的接入位，
  输出必过 `parse_proposal` + Gatekeeper，proposer 抛异常也只是 `none`

### 新增产物字段

- `<run>/audit.jsonl`、`<run>/guard.json`；`summary.json` 增 `guard` / `audit` / `degraded_steps`
- `configs/base.yaml` policy 增：`max_retrains_per_window: 8`、`max_consecutive_failures: 3`、
  `max_wall_seconds: 0`、`amplitude_factor: 2.0`

### 未完成

- SwanLab 云端项目 / `swanlab login`、`trio login` 仍未做（**必须本人**）
- 报名状态、官方数据包、企业赛提交细节仍未确认
- 跨工况域偏移流、HPO 第二层、Decision Model（企业赛）未开始
- `reports/系统说明.md`（提交三件套之一）还没写

### 下一步

1. 本人：报名状态 + `swanlab login` + `trio login`（三条外部依赖）
2. 写 `reports/系统说明.md`（怎么跑、输入输出、资源占用、五件套怎么演示）
3. 跨工况域偏移流（35Hz 训 → 40Hz 部署）：区分"磨损"与"工况变了"
4. `docker save` 出 `.tar` 并复核体积

### 阻塞

- 登录类/报名类（等本人）；官方评测平台未开放（Q8）

---

## 2026-11-20：新手可操作性补齐（操作手册 + 三个教学工具）

### 完成

- `docs/07_操作手册.md`：harness 要不要训练（三种训练拆分）、数据五步流水线、
  本地自测三步、结果解读与排障表、动作白名单（none/retrain/finetune/swap_model/reweight
  + 自动保护 rollback/kill-switch）、五件套自查表
- `scripts/inspect_data.py`：原始 CSV → 36 特征 → npz → 流切分 → 误差增长，一条命令看完整条链
- `scripts/report_run.py`：把 `summary.json`/`metrics.json` 翻成人话（去掉会误导的
  unit_gain_cost_vs_ref，改为指向 matrix.md 与静态基线对比）
- `scripts/export_view.py`：导出 Excel 可读 CSV（`view/数据_*.csv`、`view/对比_*.csv`）
- Docker Desktop 29.9.3 已装并运行；**镜像加速仍未配置**，`Dockerfile`/`requirements.txt` 未写
- 按官方 README 装好 PyTRIO 体系：`pytrio` 0.2.9（可 import）、`trio` CLI、agent skill
  `pytrio-skill` v0.2.4（全局，`~/.agents/skills`）。**未登录**（需本人 `trio login`），校赛无额度不训练
- 记录到 `docs/07` 3.3b（环境）与 5.6（把动作选择做成 Decision Model 的思路）

### 未完成

- Docker `--network none` dry-run（阻塞于镜像加速配置）
- SwanLab 云端项目 `rsi-zhixun` 仍未创建
- 五件套：白名单枚举已有，校验器/kill-switch/审计 JSONL 仍缺
- `trio login` 未做（阻塞于本人操作）；PyTRIO 支持模型清单待登录后用 `get_supported_models()` 核对
  （规则 PDF 写 Qwen3.8-27B，skill 案例用 Qwen3.5-4B，仍未消解）

### 下一步

1. `swanlab login` → 重跑一条流 → 云端可见
2. 配 `registry-mirrors` → `docker pull python:3.11-slim`
3. 写 Dockerfile 三件套 → 断网 run 通
4. 审计日志 + kill-switch 最小实现

### 阻塞

- 官方评测平台未开放（Q8）；报名状态仍未核实

---

## 2026-11-11（当天第二段）：从零代码到真实数据闭环

### 完成

- 搭建完整可运行骨架：`src/`（数据/模型/漂移监控/策略/Harness 循环/成本账本/SwanLab 封装）、
  `configs/`（6 条合成流 + 4 条真实流）、`scripts/`（smoke / stream / matrix / 特征缓存）
- 合成漂移垂直切片已通过：static 在 concept/gradual 上掉到 0.62/0.68，
  trigger/periodic 恢复 +0.13~0.22，且 trigger 比 periodic 便宜约 33%
- 接入 **XJTU-SY 轴承全寿命数据集**（公开代理数据，非官方包）：
  - `scripts/build_xjtu_cache.py` 抽取 36 维时/频特征，9,216 个快照，8 进程 131 秒
  - 新增回归任务通路（HistGradientBoostingRegressor，perf = −MAE）
  - 4 条真实流（Bearing3_1/3_2/3_4/2_3）× 3 策略 × 2 seed 跑通
- 修复真实数据暴露的三个设计缺陷：
  1. PSI 只用单步 batch（6 行）计算 → 恒为 0，全部误判 concept；改为用最近 40 步窗口
  2. 晋升门控拿"不同分布上的验证分"比较 → 挑战者永远输；改为冠军/挑战者在**同一 holdout** 上比较
  3. 分组聚合把一步压成一行 → 训练历史不足；改为保留快照级样本、同一步多样本
- 真实数据结果：静态 MAE 0.34–0.45，periodic 0.11–0.20，trigger 0.09–0.12；
  单位增益成本 periodic 92 vs trigger 143 → **周期重训更划算**（详见 `docs/05`）

### 未完成

- 队伍报名状态仍未知；官方数据包仍未开放
- SwanLab 项目 `rsi-zhixun` 仍未在云端创建（本地 `swanlog/` 已验证）
- 跨工况域偏移流、超参数第二层、LLM Harness 均未开始

### 下一步

1. 跨工况流：35Hz/12kN 训练 → 40Hz/10kN 部署
2. 策略层自进化（超参搜索）接入同一门控与成本账本
3. 登录 SwanLab 后把这批 run 重放到云端，作"完整记录"演练
4. 官方数据包开放后优先重跑 `docs/05` 第 4 节

### 阻塞

- 报名状态、官方数据包与评测平台（均等外部）

---

## 2026-11-11（项目第 0 天）

### 完成

- 读完 `赛题规则.pdf` 全文，产出 `docs/00_赛题规则解读.md`
- 核实官方赛程，发现 `plan0.md` 时间轴整体晚约 3 周，产出 `docs/01` 与 `plan1.md`
- 建立工作区文档体系（README / AGENTS / docs 五篇 / plan1）
- 确认 SwanLab 团队空间存在：`@xiangxinnidexin`（"相信你的心"，中国人民大学，北京）

### 未完成

- 队伍报名状态未知（**最紧急**）
- 官方数据包未下载
- SwanLab 项目未创建、smoke run 未跑
- 答疑群未进、问题未发
- 代码为零

### 新增问题

- Q1–Q15 全部登记在 `docs/open_questions.md`，均待确认

### 下一步

1. 今天：确认报名 + 进群发问 + 建 SwanLab 项目
2. 11-12：数据包 + schema + smoke
3. 11-18：垂直切片（基线 + 流评测 + 成本 + 4 条合成流）

### 阻塞

- 报名状态（等教务处/组委会）
- 官方数据包与评测平台（等平台开放）

---

## 决策日志

| 日期 | 决策 | 理由 | 证据 |
|---|---|---|---|
| 2026-12-20 | 发布 lora_ver30，保留 ver29 | A 保持原算法，B 降低计算量，C 分离暂态响应与长期磨损，选择器用同父模型反事实重新训练 | [实验报告](../finals/records/lora_ver30.md)、[训练方法](../finals/training/trio_v30.md) |
| 2026-11-11 | 以 `plan1.md` 取代 `plan0.md` 作为执行计划 | plan0 的日期与官方赛程冲突，且缺少资格确认与分工 | `docs/01`、`docs/02` |
| 2026-11-11 | 保留 `plan0.md` 不修改 | 留痕，便于复盘；避免历史信息丢失 | — |
| 2026-11-11 | 一人一个 SwanLab 账号，共用一个团队项目 | 规则禁止账号转借；run 需可追溯到人 | `docs/00` 第十节 |
| 2026-11-11 | 官方包未开放期间用 XJTU-SY 作代理数据 | 全寿命退化天然对应 RUL 预测；结果标 `proxy`，不冒充官方成绩 | `data/VERSION.md` |
| 2026-11-11 | 任务默认做 RUL 回归，分类作为可切换分支 | 官方赛题写"剩余寿命预测"；回归与官方口径更接近 | `docs/05` 第 2 节 |
| 2026-11-11 | 晋升必须在**同一 holdout** 上比较冠军与挑战者 | 跨分布比较会让挑战者永远输，实测真实数据 0 次晋升 | `src/harness/loop.py` |
| 2026-11-20 | Harness 本身不"训练"：校赛阶段用规则+校验，PyTRIO 微调留到企业赛 | 校赛无 PyTRIO 额度；规则版可解释、可离线、成本为 0 | `docs/07` 第 1 节 |
| 2026-11-20 | 次数上限做成两层：终身 ≤12 + 窗口 ≤8/40 步 | 主限速仍是 `retrain_cooldown`，窗口上限只防突刺；设成 4/40 会误伤正常触发式（实测 MAE 0.129→0.173，多出 1 次回滚） | `scripts/check_guard.py` F3、`experiments/matrix-*` |
| 2026-11-20 | 未实现的动作（finetune/swap_model/reweight）在白名单里"声明但不放行" | 防止 LLM 提名后被静默当 retrain 执行；没有执行器就不许选 | `src/harness/guard.py`、F1 |
| 2026-11-20 | 镜像不装 swanlab，入口固定 `RSI_SWAN_MODE=disabled` | 断网是硬约束，装了也连不上，反而制造出网尝试；云端记录由宿主机跑的实验负责 | `Dockerfile`、`scripts/entrypoint.py` |
| 2026-11-20 | 镜像把 36 维特征缓存烤进去（1.3 MB），不要求挂盘 | 评测机挂载方式未知（Q8 未确认），自包含最稳；原始 16 GB 数据集不进镜像 | `Dockerfile`、`.dockerignore` |
| 2026-11-23 | v2 把“连续 2 轮无收益就停手”放在重训之前 | v1 报告显示 C 第 4–10 轮、B 第 3–10 轮候选全被拒却仍花 4/5 epoch；停手不改变已选模型，只省算力 | `reports/v2_replay_v1.md`、v1 trial report |
| 2026-11-23 | 回归 gap 改为相对 RMSE，`best` 不再用 0 初始化 | 绝对值 600/50 会把任何阈值冲垮，导致每轮无条件重训 | `src/harness/round_controller.py`、单测 |
| 2026-11-23 | 模型裁决只允许“收窄/保持/回滚”，不允许放大预算 | 4B 基础模型可能给出不可靠建议；规则保底、模型只能减少风险，符合“受控 RSI” | `apply_verdict()`、`docs/04` §4.6 |
| 2026-11-23 | 平台入口接入 Gatekeeper（白名单/幅度/次数/kill-switch） | v1 平台路径绕过了本地闸门；专家分里的“安全/受控实验”需要证据 | `harness/contest_submission.py`、`scripts/check_guard.py` |

## 版本记录维护

每次创建提交版本时，在[版本演进记录](版本演进记录.md)追加方案、改进手段和理由；运行结束后在同一节回填结果与取舍。
