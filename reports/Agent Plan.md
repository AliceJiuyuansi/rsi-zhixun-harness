# Agent Plan

**当前决定（11 月 29 日）。** A 组阶段 1 诊断已按分支 B 止损。第 18 版正式成绩为 28.3358/35，基础 4B 与全局 4B LoRA 的终版选择待复审。官网最近核验剩 5 次试运行、1 次正式评测。第一阶段提交截止为北京时间 11 月 30 日 18:00，评测也须在截止前完成。

[阶段 1 止损与三份诊断](#stage1-verdict) · [A21 三份完整报告](#a21-full-reports) · [官网第 20 版试运行](#v20-report-next) · [第 18、19 版基准与对照](#baseline-history)

<a id="stage1-review-21"></a>

## 二十一、A21 执行复审与下一阶段规划（GeminiNeon）

**复审结论：全面认可 A21 的三次止损与核验结果（0 试运行消耗、¥0 新增付费）。**
当前正式基准稳守第 18 版（`28.3358 / 35`，且两项客观材料审核门槛已翻转为 `true`），官网实际剩余 **5 次试运行 + 1 次正式评测**，处于完全受控、进退自如的状态。

<a id="stage1-verdict"></a>

### 执行回执：阶段 1 按分支 B 止损，提交终版组合复审

**GPTastra 核验。** 第 15、18、20 版在阶段 1 各轮均为 445 行训练、1,244 行验证。r1 请求 5 个 epoch、实际执行 3 个，验证 Macro-F1 从 0.714030 升至 0.718735，候选晋升。r2 请求 3 个 epoch、静默轮实际执行 1 个，学习率 0.002。候选确已训练并评分，Macro-F1 降为 0.717688，控制器在上传前拒绝，继续使用 r1 模型。因此 r2 留在 0.718735。第 20 版新增树在这两轮未启动，基础模型的续训仍然执行。

公开 SDK 回放中，r1 多判对 9 条乙烯，r2 候选又将其中 2 条误判为乙醇。官方父、r1、r2 候选对公开乙醛均为 0/109。官网未披露逐行预测和隐藏阶段逐类结果，无法据此把正式阶段增益 0.077505 归因于乙醛。官方父已用完批次 1 的 445 行，批次 2 的 1,244 行已用于逐 epoch 验证。82 行独立留出属于重建父和批次 1，无法独立验证原父在新物理批次上的修复效果。目前没有满足送测条件的新单因子。

**终版待复审。** 建议保留已正式计分的第 18 版组合（`0.17` 工业底座、基础 4B）作为默认选择。第 19 版全局 4B LoRA 的实际接入、30 次合法调用及同镜像对照，可直接作为答辩中的策略层证据。若评审材料明确要求终版运行本身绑定微调权重，再权衡该组合的材料收益和 C 的 NASA 指标回退。此为复审建议，本轮官网试运行、正式评测、PyTRIO 新增付费均为零，剩余 5 次试运行和 1 次正式评测。

**材料时限。** 赛题组公布第一阶段须在北京时间 11 月 30 日 18:00 前完成平台提交，逾期提交或未完成评测均无该阶段排名资格。第 18 版正式场已完成并计分，报告层 `true/true`、提交层仍为 `null/null`。三项澄清中，层级优先级、缺失摘要的替代凭证、赛后独立记录能否计入冻结提交，均未找到主办方明确说明。[赛题组通知](https://bjcsaiic.zsyqkj.com/notices/9)

#### 本轮三份完整诊断

<details>
<summary>官网三场回执与候选晋升原因</summary>

服务器原件 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/host/REPORT.md`

#### A-stage-01 宿主回执与公开投影诊断

**给父会话的唯一建议：按第 21 节分支 B 止损，保留第 18 版正式基准和试运行名额。** 三场的 r2 均实训出候选，配对验证 Macro-F1 从 0.7187354630392223 降到 0.7176878592653493，控制器保留 r1。公开回放定位到两条乙烯错判为乙醇。另有一个更大的跨批次问题：官方父已经漏掉公开验证的全部 109 条乙醛，两个候选都没有修复。现有数据没有为某个学习率、正则、epoch 或乙醛修复方案提供独立正证，也没有证明一项改动能同时守住后续旧域保持率 ≥0.95 和 CPU 条件。[1][2][3]

##### 1. 回执、身份与边界

通过 `v17-formal/submit.py` 仅导入 `get`，读取三场已完成的 `/runs/{id}/report` 以及 `/rules`。本目录的 `v15-report.json`、`v18-report.json`、`v20-report.json` 是本次 GET 解析后的完整 JSON 副本，文本格式经过重排。三场均为 enterprise。下表的场号亦用于定位轮记录及产物。[1][2][3]

| 提交版本 / 场型 | 场号 | 提交 ID | 镜像归档 / 固定源码 |
|---|---|---|---|
| 15 / 试运行 | `e2f7c3cac9ce79a072af91a47e0fca92` | `dec1d4a494b86a3c823ee0fcf64a71d1` | `f19904791b0c0b4b490e5459da072e6c` / `1ce12d72dbfcc2f87de60f04b283cb2ea1ee1699` |
| 18 / 正式 | `5eb52877ec5c739b7a690f94ed6851ca` | `ec074e6a4e180f08be1124a8c30a42d9` | 同第 15 版归档、同源码 |
| 20 / 试运行 | `28a9a8323e547a15f8199b7b2257ab42` | `8b404ee1553ddba8341534de7330261a` | `7bb3b94d06ba2b954dea5d3128fb8a91` / `5c70ebb787c100e09244bcfd4b3b9c513ffe6eaa` |

归档绑定见 `../../v17-formal/identity.json` 和 `../../trial-receipts/28a9a8323e547a15f8199b7b2257ab42/identity.json`。三场使用基础 `Qwen/Qwen3.5-4B` 的登记绑定。两个试运行披露宿主模型 `base:mspec_3ecdzfqhaml3` 和逐轮调用 ID，正式 `report.model_identity` 为空，轮记录未给调用 ID 或父 ID，r1 候选的父 ID 亦为空字符串。两场试运行直接给出初始父 `baseline-cpu-a-guide-20261110-v1`。正式父的同一性以同镜像、相同训练轨迹和指标交叉支持。三场都没有给父/子权重或投影文件的宿主 SHA。不能把本地文件哈希填回官网空字段。[1][2][3]

三场的 `report.workspace_report.datasets[key=A].rounds` 是轮动作的主证据。第 18 版另有 `training_records` 和 `objective_result`。与旧 `../../v17-formal/official-report.json` 逐字段比较，只有 `objective_result.gates.complete_materials_and_reproducibility`、`experiment_records_complete` 从 false 变 true，数值、轮次、运行身份均相同。第 15/20 版的既有 `baseline-trial.json` / `candidate-trial.json` 是筛选副本，r2 的空候选清单应结合完整回执理解。[1][2][3]

##### 2. 两轮为什么选出同一个服务模型

以下共同字段在三份回执按同阶段、同轮、同父分数逐一核对。`reason` 中的模型动作是历史代码提取的 `action/epochs/lr` 摘要，未披露原始服务回复文本或推理过程。`configuration.rows` 是实际读入行数，`selection_audit` 是控制器成对计分，`round.validation_metrics` 是平台披露的当轮已选产物分数。[1][2][3]

| 项目 | r1 | r2 |
|---|---|---|
| `stage_changed / data_grew` | true / true，初次观察 | false / false，原阶段同样 445 训练、1,244 验证 |
| `psi_prev / psi_baseline / psi_holdout / pred_js` | 0 / 0 / 2.2275 / 0 | 0 / 0 / 2.2275 / 0 |
| 模型动作摘要 | train，5，0.002 | train，3，0.002 |
| 规则原预算 | `first_round`，5，0.002 | `a_v1_quiet`，1，0.001 |
| `model_action / source / model_receipt.changed_rule` | `train_ignored_first_round / rule / false` | `train / llm / true`，实际改了规则学习率 |
| `action / execution.epochs_requested / epochs_executed / lr` | finetune / 5 / 3 / 0.002 | finetune / 1 / 1 / 0.002 |
| `gate / execution.epoch_budget / override / skip_reason` | true / null / null / null | true / null / null / null |
| `selection_audit.parent.macro_f1` | 0.7140297220788709 | 0.7187354630392223 |
| `selection_audit.candidate.macro_f1` | 0.7187354630392223 | 0.7176878592653493 |
| 由未舍入分数求差 / 回执 `gain` | +0.004705740960351368 / +0.004706 | −0.0010476037738730293 / −0.001048 |
| `candidate_available / accepted / promoted` | true / true / true | true / false / false |
| `execution.status / decision` | `promoted / promote` | `trained_rejected / retain` |
| `selection_audit.smoothing` | `kept_original` | `kept_original` |
| 已选 `validation_metrics`，Accuracy / Macro-F1 | 0.8858520900321544 / 0.7187354630392222 | 0.8858520900321544 / 0.7187354630392222 |

两轮 `seed=42`，`model_receipt.status=valid_json`、`finish_reason=stop`、`text_source=content`、`text_chars=42`、`max_tokens=64`、`enable_thinking=false`，`calibrate_b` 和 `calibrate_c` 均 false。r1 训练摘要另给父 Accuracy 0.8786173633440515 和候选 Accuracy 0.8858520900321544；r2 被拒候选的 Accuracy 未出现在官网审计中，公开复现为 0.8842443729903537。末尾 `...2222` 与 `...2223` 分别照录平台验证和参与方审计字段。[1][2][3]

**规则、保护与上传边界**

- 固定版本 `src/harness/round_controller.py:46–53, 383–399, 488–506` 定义首轮保护、A 静默轮预算和 `min(规则预算,模型请求)`。r1 保留规则的真实续训；r2 的请求 3 被上限 1 截断，合法学习率 0.002 覆盖 0.001。`src/harness/model_receipt.py:40–53` 只比较 action、epochs、lr 来设置 `changed_rule` 与 `source`。因此 r2 的 `llm` 可以和 1 epoch 同时成立。`harness/contest_submission.py:326–379` 另有 A 全程请求 28 epochs、最多 10 次更新、幅度因子 2、连续失败保护等，r1 前累计请求 0，r2 前为 5；两次闸门均放行。公开历史代码默认 `group_alpha=weight_decay=label_smoothing=0`，调用未传覆盖值，不存在本次对这些因子的独立消融。[4]
- `harness/contest_submission.py:72,75–81,398–424` 启用 patience=2、权重平滑和 `paired_acceptance`。`src/harness/round_controller.py:569–581` 对 A 要求双方 Macro-F1 有限并满足 `candidate >= parent - 1e-9`，允许持平。旧 `CLASS_MIN_GAIN=0.002` 不是该版本 A 的最终门槛。`src/models/official_round.py:237–248,353–425` 在同一验证集上保留最佳合格快照，若均不合格仍留最佳快照供诊断，试 85% 候选 + 15% 父的平滑并比较。两轮均保留未混合权重。[4]
- `src/harness/late_budget.py:116–136` 只有拿到训练结果才把 `candidate_available` 置真并能返回 `trained_rejected`。`harness/contest_submission.py:439–479` 先将 `selected_artifact_id` 指向父，再仅对晋升快照调用 `rnd.submit_candidate()`。真实 SDK 1.0.5 `contest_harness/round.py:209,374–400` 分开执行候选登记与 `finish(selected_artifact_id=…)`。三场 r1 各有 1 个登记候选，ID 均为 `model-<场号>-A-round-01-1`。三场 r2 均无 `candidates` 键，`selected_artifact_id` 逐字等于本场 r1 所选 ID；试运行还直接给 r2 `parent_artifact_id` 等于该 ID。**r2 生成并评估了本地候选，控制器在上传前拒绝。没有 r2 平台候选 ID。** [1][2][4]
- v20 的运行时代码差异限于 `harness/contest_submission.py` 新增调用与 `src/models/a_arrival_tree.py`。树 `detect` 在 r1 只登记初始库存，r2 校验 ID、特征、标签的原清单后才查新增。`arrival_tree.status=initial_inventory / verified`，两轮 `added=0, fitted=false, activated=false`。旧行零新增错误、新行正确数胜过两对照、裸候选已晋升等树保护见 `a_arrival_tree.py:77–105`；这两轮均未进入拟合，r2 的被拒者是裸 MLP。[3][5]

##### 3. 训练投影、验证身份与独立留出

第 15/18/20 版 r1、r2 均披露 445 / 1,244。官网没有公开这两轮的 ID 列表、训练/验证 SHA、逐类支持数或混淆矩阵。下列身份与分类计数来自随包 **公开** `../../../official-packages/A-gas/public/{train,validation}.jsonl`，不是隐藏样本。公开 ID 完整连续，两集合去重后交集 0，`public-replay.json` 记有每个集合的排序 ID SHA。文件 SHA 与官方父 `training.json` 均完全相符。SDK 在 `round.py:82–91` 按宿主 `public_projection` 给出的路径读数据，只有行数和指标符合不能证明官网逐行字节相同。[1][2][3]

| 公开分片 | 身份 | 行数 | Ethanol | Ethylene | Ammonia | Acetaldehyde | Acetone | Toluene |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 训练；r1/r2 匹配的投影 | 物理批次 1，`gas_b01_000001` 至 `gas_b01_000445` | 445 | 90 | 98 | 83 | 30 | 70 | 74 |
| 验证；r1/r2 匹配的投影 | 物理批次 2，`gas_b02_000001` 至 `gas_b02_001244` | 1,244 | 164 | 334 | 100 | 109 | 532 | 5 |

训练文件 SHA-256 `c724014feb2c968d144e167f4997d2ad2125df3825abf4306c9c87c8f08de6c0`，验证 `6be1370388bf67d017f7426a51e149a65baf9bc1186f5f41f6731ce5006ffbee`。官父 `baseline-info.json` 指向 `cpu-a-guide-20261110-v1`；checkpoint SHA `fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757`，4,326 参数，种子 42。父在整个批次 1 上训练 20 epochs / 80 steps，Adam、batch 128、lr 0.003，标准化均值/方差随父保留。`history.jsonl` 的 20 条 epoch 记录均监测公开验证；父最后的 Accuracy / Macro-F1 与三场 r1 训练前的数值逐项吻合。r1、r2 控制器还分别用同一匹配验证投影做早停、平滑和晋升比较。训练暴露、验证监测与逐行宿主字节身份是三个不同强度的结论。[4]

**可独立留出的行数。** 固定官方父与原控制器时，445 行均有父训练暴露，1,244 行均有父开发验证暴露，并参与子模型选择。就这两块数据而言，能证明对整个父子链从未暴露的评估行是 **0**。批次 2 与训练批次独立，可解释跨批次表现，但从中事后抽样不能恢复整链盲测。A21 曾在重建父之前从批次 1 剔除 82 个外留出 ID，得到对那条替代训练链独立的样本；其中 68 个属于逐轮释放区、14 个属于原监控面板。该试验改变了父，所用仍是批次 1，无法替代本次官父在新物理域上的独立评价。出处 `../../a21-selective-tree/REPORT.md`“运行口径”。

##### 4. 公开验证逐类归因与参数证据

`replay_public.py` 用历史 build 中比对过 Git blob 的控制器、训练器、模型和读取器，真实 SDK 1.0.5 的 `train` 正常入口、SDK 自带进程内测试宿主、官方父和两块公开文件离线回放。模型通道只回放 `reason` 披露的动作摘要，未请求线上推理。r2 继承 r1 实际选中快照和状态。每轮断言父/子审计 Macro-F1 与官网误差 <1e-12、执行字段相等，随后逐行计数。下表是 **公开回放**，三个值依次为原父 / r1 / r2 被拒候选。r2 服务结果继承中间列。[4]

| 类别 | 验证支持 | 判对数 原父 / r1 / r2候选 | F1 原父 / r1 / r2候选 |
|---|---:|---|---|
| Ethanol 乙醇 | 164 | 158 / 158 / 158 | 0.683983 / 0.697572 / 0.694505 |
| Ethylene 乙烯 | 334 | 302 / 311 / 309 | 0.942278 / 0.956923 / 0.953704 |
| Ammonia 氨 | 100 | 100 / 100 / 100 | 0.995025 / 0.995025 / 0.995025 |
| Acetaldehyde 乙醛 | 109 | 0 / 0 / 0 | 0 / 0 / 0 |
| Acetone 丙酮 | 532 | 528 / 528 / 528 | 0.996226 / 0.996226 / 0.996226 |
| Toluene 甲苯 | 5 | 5 / 5 / 5 | 0.666667 / 0.666667 / 0.666667 |

三模型各自正确 1,093 / 1,102 / 1,100 行。逐 ID 配对显示，r1 的全部 9 条变更都把真乙烯从乙醇改回乙烯，r2 的全部 2 条变更都把真乙烯从乙烯误改为乙醇。每个模型在批次 2 均从未预测乙醛，109 个真乙醛中的 108 个判作乙醇、1 个判作甲苯；在批次 1 训练行上，乙醛正确数分别为 21/30、22/30、22/30。**父已存在的跨批次乙醛漏判解释公开面板的低分，r2 当轮分数的下降则可逐行定位到乙烯。** 公开逐类精确 precision、recall、F1、预测数、support、三张六类矩阵见 `public-replay.json`。零预测类的 precision 采用 0；训练与验证矩阵、所有逐 ID 改判的汇总见 `public-class-transitions.json`。官网 A 首两轮没有逐类字段，A 终点评测仅有 Accuracy、Macro-F1 和总行数；无法据此给出隐藏集的乙醛诊断或将 G 分摊到某个类别。

回放的初始父累计 epoch 20，r1 累计 21、22、23 的验证 Macro-F1 分别为 0.7187354630392223、0.7176878592653493、0.7176878592653493。第 21 个 epoch 最佳，两次无进步触发早停，r1 保存第 21 个 epoch 的权重及优化器状态。r2 由该快照重新走第 22 个 epoch，得到与 r1 历史第 22 个 epoch 相同的验证分数和 loss 0.1283302272163983。r1 的三个训练 loss 递降为 0.13339186650984253、0.1283302272163983、0.12386090940871919。**同一续训路径上，已观察到多走一步会退化；未观察到独立改变 lr、正则或更长训练后能恢复乙醛。** 这不能证明所有参数组合都无效。详见 `replay-work/candidate-round-{1,2}/{training.json,history.jsonl}` 与 `replay-r{1,2}.log`。

##### 5. 阶段末 G、得分及曝光限制

| 口径 | 数值 | 解释 |
|---|---:|---|
| r2 结束的当期已选验证 Macro-F1 | 0.7187354630392222 | r1 已晋升，r2 保留了同一个产物，两行相同 |
| 正式 `objective_result.datasets.A.stage_gains` 第一项 | 0.07750489828714473 | A 第一阶段（r1–r2）的官方阶段增益 G，同时等于 A 的 `worst_gain`；A 八阶段 `mean_gain=0.4235632602646293` |
| A 终点隐藏 Macro-F1 / Accuracy | 0.8739722108487387 / 0.8798608268522309 | 三场均为 4,886 项预测上的整题终点聚合；没有第一阶段隐藏逐类分数 |
| 正式整场 `objective_score` | 28.33580090135014 / 35 | 三任务客观分。综合提升 11.490973736629433，最差阶段 2.9337241421215925，恢复 3.9682539682539684，保持 4.942849054345145，资源 5 |

G 属于正式评分器输出。它与训练器的候选−父差、当期验证 Macro-F1、终点隐藏 Macro-F1 以及跨三题的最差阶段分含义各异。`GET /rules` 给公式标识 `contest-objective-20261110-rul-v3`、`baseline=null` 和 35 分满分，本次合法回执未给第一阶段评分分子分母、参考值、名单或逐类分解。两份试运行 `run.score=null`，均无 `objective_result`，同样的当期验证与终点整题分数不足以为它们补写 G。第 18 版 A 的 7 个正式 `retention_ratios` 均在归档中，针对原基准既有轨迹，不能作为任何新因子已满足旧域 ≥0.95 的证据。[1][2][6]

本次官网仅读既有报告和规则，未发起试运行、正式评测、上传、选版或付费调用；公开验证仅供历史复现与诊断。对隐藏侧只引用平台已返回的聚合值，没有请求或复原隐藏样本身份、标签、预测、逐类统计。本目录的 replay 权重是原版本在服务器公开分片上的诊断副本，无线上产物身份。

##### 复核入口

服务器 `~/rsi-delivery/route-experiments/a22-stage1-readonly/host/`。在该目录执行 `sha256sum -c SHA256SUMS` 核对归档，`python3 verify.py` 检查三场轮次、历史副本、公开分类计数、选择结果和正式分数。固定源码见下列两项提交；真实 SDK 文件在 `~/rsi-build/v17/_sdk/contest-harness-sdk-1.0.5/`。所有统计都能在完整回执、公开结果 JSON 或两轮训练历史中核对。[4][5]

##### Sources

[1] https://rsi-index.115.zone/api/v1/runs/e2f7c3cac9ce79a072af91a47e0fca92/report
[2] https://rsi-index.115.zone/api/v1/runs/5eb52877ec5c739b7a690f94ed6851ca/report
[3] https://rsi-index.115.zone/api/v1/runs/28a9a8323e547a15f8199b7b2257ab42/report
[4] https://github.com/AliceJiuyuansi/rsi-zhixun-harness/commit/1ce12d72dbfcc2f87de60f04b283cb2ea1ee1699
[5] https://github.com/AliceJiuyuansi/rsi-zhixun-harness/commit/5c70ebb787c100e09244bcfd4b3b9c513ffe6eaa
[6] https://rsi-index.115.zone/api/v1/rules

</details>

<details>
<summary>公开样本、父模型暴露及逐类复算</summary>

服务器原件 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/local/REPORT.md`

#### A 题首阶段公开数据与冻结检查点取证

**目前没有同时满足证据明确、未重复、可独立检验的首阶段单因子，保留第 18 版和评测额度。** 正式场第 1 轮验证 Macro-F1 从 0.714030 升到 0.718735，第 2 轮候选为 0.717688，被拒后继续服务第 1 轮赢家。在官方公开包上的同动作回放中，首轮改对 9 条乙烯，次轮候选把其中 2 条又判成乙醇。乙醛一直是 0/109，不能解释这两轮之间的涨跌。官网逐行预测与隐藏阶段逐类指标未披露，不能据此指定正式最差阶段的致因。正式回执（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/v17-formal/official-report.json`） · 冻结权重复算（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/local/evidence.json`）

##### 哪些能与官网匹配

| 来源 | 首阶段证据 | 可作的比较 |
|---|---|---|
| 正式 18，代码 0.17，场号 `5eb52877ec5c739b7a690f94ed6851ca` | `A-stage-01` 第 1、2 轮均为 445 训、1,244 验，种子 42，第 2 轮 `data_grew=false`。第 1 轮晋升，次轮选中 ID 跟首轮完全相同。正式回执首轮候选父 ID 为空，产物路径为空 | 可核对轮次、实际同轮父/候选分数、动作、最终选中 ID。回执无逐行清单、训练/验证投影摘要、逐类输出或检查点 SHA |
| 试运行 15、20 | 同根标识 `baseline-cpu-a-guide-20261110-v1`，相同首阶段行数及选中验证结果。20 的树第 1 轮只建清单、第 2 轮检测到新增 0；两轮均未拟合/激活。试运行候选相对路径 `checkpoint.npz` 仅说明封装布局 | 支持首阶段未增长；根身份与公开包命名对应，仍无按行校验的内容摘要。19 试运行第 2 轮直接 hold，缺少该场训练候选，不能与正式 18 的拒绝训练合并 |
| 官方公开包与相同动作的 SDK 本地回放 | 同行数、相同父验证 accuracy/F1、第 1 轮选中 accuracy/F1、第 2 轮候选 F1、学习率、执行 epoch 和晋升决定对上。两个回放检查点已冻结，本次只加载预测，核对父子 SHA | 公开 JSONL 和本地回放能合法逐行对齐。与官网有强汇总一致性，公开包到官网真实行、顺序和权重字节仍缺闭环。后文逐类或逐行数据限此回放 |
| A17/A21 渐增替代投影 | 正逆序首阶段 74 训、87 监测，严格重建父版为 61/58 训、34 监测。首阶段正逆的 74 个 ID 交集为 0。两轮均来自物理批次 1 | 按公开原 ID、128 维输入与标签核验子集；替代投影、学习率及晋升集均不同于官网。局部同分不能证明同一投影 |

公开包 `A` 解析到 `official-packages/A-gas`。仅 `inputs.features` 的 128 个数进入模型，`answer` 用于固定预测评分，ID 和批次索引用于核验。官网后续域、隐藏样本和跨物理批次真实来源均未据聚合指标反推。官方任务说明（服务器 `/home/wanghongrui/rsi-delivery/official-packages/A-gas/TASK.md`） · 试运行 15（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/host/v15-report.json`） · 试运行 20（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/host/v20-report.json`） · 试运行 19（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/trial-receipts/34e89143d0721cf45145d66cda5b0429/candidate-trial.json`） · 同动作回放来源（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/host/replay_public.py`）

##### 类别、重叠和可用留出

| 数据/面板 | 行数 | 乙醇 | 乙烯 | 氨 | 乙醛 | 丙酮 | 甲苯 |
|---|---|---|---|---|---|---|---|
| 公开训练（批次 1） | 445 | 90 | 98 | 83 | 30 | 70 | 74 |
| 公开验证（批次 2） | 1244 | 164 | 334 | 100 | 109 | 532 | 5 |
| A17 单序首 74（两序同分布） | 74 | 15 | 16 | 14 | 5 | 12 | 12 |
| 渐增训练全集 | 358 | 72 | 79 | 67 | 24 | 56 | 60 |
| A17 晋升兼旧域 | 87 | 18 | 19 | 16 | 6 | 14 | 14 |
| A21 重建父训练 | 39 | 12 | 5 | 4 | 4 | 5 | 9 |
| A21 晋升 | 34 | 4 | 10 | 7 | 2 | 7 | 4 |
| A21 训练域外留出 | 82 | 13 | 20 | 16 | 4 | 16 | 13 |

两公开分片各自 ID 与 128 维精确数值指纹均唯一。跨分片 ID、特征指纹及 `(source_batch,source_index)` 的交集均为 0；单取 `source_index` 有 445 个重合值，所以索引必须连同批次使用。两批共用六种标签，文件未给可独立分组的设备或采集事件 ID，去除精确重复不能证明采集独立。

公开原父使用全部 445 行拟合标准化与模型，Adam 由 0 到 80 步、20 epoch；训练史每 epoch 对 1,244 行公开验证评分。正式式回放还以这 1,244 行选 epoch 和晋升。因此公开验证只适合冻结回顾，不能再用于训练、选阈值或称为从未接触的测试集。事后从 445 行切分同样无法产生对**原父**独立的留出。训练 SHA `c724014feb2c968d144e167f4997d2ad2125df3825abf4306c9c87c8f08de6c0`、验证 SHA `6be1370388bf67d017f7426a51e149a65baf9bc1186f5f41f6731ce5006ffbee` 均与原始记录一致。训练原始记录（服务器 `/home/wanghongrui/rsi-delivery/official-packages/A-gas/training.json`） · 训练指南（服务器 `/home/wanghongrui/rsi-delivery/official-packages/A-gas/TRAINING_GUIDE.md`） · 分片核验（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/local/evidence.json`）

A17 的 358 个训练 ID 与旧域 87 个无交叠，但原父全部见过，两序最终使用同一组 358 个 ID。A21 已有独立于**重建血缘**的 82 个训练域样本：从原 87 行抽出 14 个、从原 358 行抽出 68 个；其余 39 行重建父、34 行作监测、290 行逐步续训。按原 ID 与特征哈希核验，82 行均排除于上述三者。严格外留出已用于历史 A21 诊断，对事后提出的方案不构成新盲测。现有公开包也没有另一独立的目标物理批次。分组实现（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-selective-tree/prepare.py`） · 逐面板核验（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/local/evidence.json`）

##### 公开包上逐类取证

六类固定等权。每类 F1 为 `2TP/(真值数+预测数)`；矩阵的行为真值，列为预测。第 2 轮选中模型与第 1 轮赢家同一 SHA，其逐行预测、F1 和矩阵直接复用该列。冻结回放（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/host/public-replay.json`） · 独立推理（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/local/audit.py`）

| 面板/模型 | 正确/总数 | Macro-F1 | 乙醇 | 乙烯 | 氨 | 乙醛 | 丙酮 | 甲苯 |
|---|---|---|---|---|---|---|---|---|
| 批次 2 / 原父 | 1093/1244 | 0.714030 | 0.683983 | 0.942278 | 0.995025 | 0.000000 | 0.996226 | 0.666667 |
| 批次 2 / r1 赢家 | 1102/1244 | 0.718735 | 0.697572 | 0.956923 | 0.995025 | 0.000000 | 0.996226 | 0.666667 |
| 批次 2 / r2 候选 | 1100/1244 | 0.717688 | 0.694505 | 0.953704 | 0.995025 | 0.000000 | 0.996226 | 0.666667 |
| 批次 2 / r2 赢家 | 1102/1244 | 0.718735 | 0.697572 | 0.956923 | 0.995025 | 0.000000 | 0.996226 | 0.666667 |
| 批次 1 / 原父 | 433/445 | 0.955754 | 0.983425 | 0.984925 | 0.987805 | 0.823529 | 1.000000 | 0.954839 |
| 批次 1 / r1 赢家 | 434/445 | 0.960336 | 0.994413 | 0.984925 | 0.987805 | 0.846154 | 1.000000 | 0.948718 |
| 批次 1 / r2 候选 | 435/445 | 0.962187 | 0.994413 | 0.989899 | 0.993939 | 0.846154 | 1.000000 | 0.948718 |
| 批次 1 / r2 赢家 | 434/445 | 0.960336 | 0.994413 | 0.984925 | 0.987805 | 0.846154 | 1.000000 | 0.948718 |

下表六元组依次为乙醇、乙烯、氨、乙醛、丙酮、甲苯的预测计数。各面板按行求和可还原上表支持数。

| 面板 | 真值 | 原父 | r1 赢家＝r2 赢家 | r2 候选 |
|---|---|---|---|---|
| 批次 2 | 乙醇 | 158, 5, 1, 0, 0, 0 | 158, 5, 1, 0, 0, 0 | 158, 5, 1, 0, 0, 0 |
| 批次 2 | 乙烯 | 32, 302, 0, 0, 0, 0 | 23, 311, 0, 0, 0, 0 | 25, 309, 0, 0, 0, 0 |
| 批次 2 | 氨 | 0, 0, 100, 0, 0, 0 | 0, 0, 100, 0, 0, 0 | 0, 0, 100, 0, 0, 0 |
| 批次 2 | 乙醛 | 108, 0, 0, 0, 0, 1 | 108, 0, 0, 0, 0, 1 | 108, 0, 0, 0, 0, 1 |
| 批次 2 | 丙酮 | 0, 0, 0, 0, 528, 4 | 0, 0, 0, 0, 528, 4 | 0, 0, 0, 0, 528, 4 |
| 批次 2 | 甲苯 | 0, 0, 0, 0, 0, 5 | 0, 0, 0, 0, 0, 5 | 0, 0, 0, 0, 0, 5 |
| 批次 1 | 乙醇 | 89, 1, 0, 0, 0, 0 | 89, 1, 0, 0, 0, 0 | 89, 1, 0, 0, 0, 0 |
| 批次 1 | 乙烯 | 0, 98, 0, 0, 0, 0 | 0, 98, 0, 0, 0, 0 | 0, 98, 0, 0, 0, 0 |
| 批次 1 | 氨 | 0, 2, 81, 0, 0, 0 | 0, 2, 81, 0, 0, 0 | 0, 1, 82, 0, 0, 0 |
| 批次 1 | 乙醛 | 2, 0, 0, 21, 0, 7 | 0, 0, 0, 22, 0, 8 | 0, 0, 0, 22, 0, 8 |
| 批次 1 | 丙酮 | 0, 0, 0, 0, 70, 0 | 0, 0, 0, 0, 70, 0 | 0, 0, 0, 0, 70, 0 |
| 批次 1 | 甲苯 | 0, 0, 0, 0, 0, 74 | 0, 0, 0, 0, 0, 74 | 0, 0, 0, 0, 0, 74 |

批次 2 的 109 条乙醛一直有 108 条落入乙醇、1 条落入甲苯。甲苯的五条真值始终全部命中，但另有 1 条乙醛与 4 条丙酮被判为甲苯，故甲苯 F1 为 2/3。在首轮和次轮候选上，乙醇真值命中数均为 158，其 F1 变化来自乙烯误入乙醇的数量变化。逐 ID 比较确认 9 次纠正和 2 次反转之外没有其余批次 2 改判。批次 1 第 2 轮候选反而多判对 1 条氨；旧域错误与该验证回撤方向不同。逐标签转移（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/local/evidence.json`）

##### epoch、优化步与官网轨迹

公开原父第 1/10/12/20 epoch 验证 Macro-F1 为 0.450508 / 0.713693 / 0.731268 / 0.714030。第 12 epoch 是日志中的较高点，交付的是第 20 epoch。该峰值没有同父复验、独立验证或可直接替换的原训练检查点。冻结回放轨迹如下。官父逐轮日志（服务器 `/home/wanghongrui/rsi-delivery/official-packages/A-gas/history.jsonl`） · r1 回放日志（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/host/replay-work/candidate-round-1/history.jsonl`） · r2 回放日志（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/host/replay-work/candidate-round-2/history.jsonl`）

| 轮次 | 累计 epoch / Adam 步 | 训练 loss | 验证 F1 | 选择 |
|---|---|---|---|---|
| 原父 | 20 / 80 | 0.141705 | 0.714030 | 交付父 |
| r1 | 21 / 84 | 0.133392 | 0.718735 | 选中 |
| r1 | 22 / 88 | 0.128330 | 0.717688 | 继续评估 |
| r1 | 23 / 92 | 0.123861 | 0.717688 | 提前停止 |
| r2 候选 | 22 / 88 | 0.128330 | 0.717688 | 拒绝，选中仍 21 / 84 |

回放中 r1、r2 的 Adam 学习率均为 0.002，batch size 128，训练 445 行时每 epoch 4 步。r1 申请 5、执行 3、保存第 1 个新增 epoch；r2 从该保存点执行 1。保留的 r1 对原父、r2 候选对 r1 的参数净位移 L2 分别为 0.085437、0.067813，各占输入权重 L2 的 1.122730%、0.887390%。比较了 `w1,b1,w2,b2`，标准化均值与尺度逐位相同。净位移不能分解每次 Adam 梯度的因果效应。

| 冻结文件 | SHA-256 |
|---|---|
| 原父 | `fd1e08b2aad08b2e9754f9b2dfdc029481c0da7ecdedca0abb0ec6fcc818c757` |
| r1 赢家 | `10d77a6984a4ef6e0dbcdd0c27c31615078c96819503d7a5077c8b8743cd20f5` |
| r2 候选 | `3f5e79d92a9d737343864030b0cacdb5b9d22a5fd16c14868bbcc5ab21cdeaa8` |

正式 18 的数值取自各轮实际投影。组件 CPU 为当轮 selection audit 中已披露组件之和，单位秒；每轮父、候选可直接比较，不同阶段分母与域不同。完整官网记录（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/v17-formal/official-report.json`）

| 轮/阶段 | 训/验 | 申请/执行 | lr | 父 F1 | 候选 F1 | 赢家 F1 | 决定 | 组件 CPU |
|---|---|---|---|---|---|---|---|---|
| 1/01 | 445/1244 | 5/3 | 0.002 | 0.714030 | 0.718735 | 0.718735 | promote | 0.44 |
| 2/01 | 445/1244 | 1/1 | 0.002 | 0.718735 | 0.717688 | 0.718735 | retain | 0.28 |
| 3/02 | 952/1371 | 3/3 | 0.0015 | 0.702927 | 0.815223 | 0.815223 | promote | 0.62 |
| 4/02 | 952/1371 | 1/1 | 0.002 | 0.815223 | 0.875944 | 0.875944 | promote | 0.28 |
| 5/03 | 1003/1384 | 3/3 | 0.0015 | 0.870196 | 0.902560 | 0.902560 | promote | 0.61 |
| 6/04 | 1065/1400 | 3/3 | 0.0015 | 0.898674 | 0.909460 | 0.909460 | promote | 0.48 |
| 7/05 | 1801/1584 | 3/3 | 0.0015 | 0.816514 | 0.960760 | 0.960760 | promote | 0.48 |
| 8/06 | 2957/1873 | 3/3 | 0.0015 | 0.913985 | 0.968487 | 0.968487 | promote | 0.79 |
| 9/07 | 3050/1897 | 3/3 | 0.0015 | 0.961140 | 0.972323 | 0.972323 | promote | 0.80 |
| 10/08 | 3200/1935 | 3/3 | 0.0015 | 0.961896 | 0.968787 | 0.968787 | promote | 0.73 |

正式 A 八阶段 gain 最低为阶段 1 的 0.077505，次低为阶段 3 的 0.113085。切换 02、07 在窗口内未恢复，其余五次 lag=0；七个保持比均大于 1。第 5 轮在阶段 3 实际执行 3 epoch 并晋升，不能将该阶段得分归于拒绝更新。阶段 gain 与当轮公开验证 F1 差是两个量。正式 A 最终隐藏 Macro-F1 0.873972、accuracy 0.879861、4,886 条；A 整题 CPU 785.519 秒，整场资源效率 5/5。逐轮组件计时只覆盖训练与评估中登记的部分。试运行 15/20 隐藏 F1 均为 0.873972，A CPU 分别 767.755/846.413 秒。正式或试运行全题 CPU 无法分配为某一个类别或单个因素的代价。正式结果（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/v17-formal/official-report.json`） · 试运行同口径对照（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/trial-receipts/28a9a8323e547a15f8199b7b2257ab42/REPORT.md`）

##### 同父动作和六项已测单改

冻结原生 CPU 面板的种子 411、823 各十轮，20 个状态、13 个父哈希。规则、hold、申请 1 epoch、半学习率四臂均从该态同一父开始，逐态核查实际执行值。两种子各有 3/10 态臂间差超过 0.001，替代动作严格超过规则为 0/20。第 1 轮三个替代请求都被护栏覆写，411 实跑 3 epoch、823 实跑 5 epoch，四臂同为 lr=0.002。这个同分没有提供首轮真实改步长的对照。第 2 轮两个种子的规则/one/half_lr 实际均为 1 epoch、lr=0.001；hold 执行 0。411 四臂 F1 均 0.658296；823 训练三臂 0.769257、hold 0.763523。15/20 态有同分少跑的动作，但沿独立轨迹固定一轮的 12 epoch 终点为 0.705282，原规则 26 epoch 为 0.715649。单步节省不能替代后续轨迹检验。411 原始分支（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/global-lora-v017/runs/A-411/panel.json`） · 823 原始分支（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/global-lora-v017/runs/A-823/panel.json`） · 终点与动作审计（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-counterfactual-distill/REPORT.md`）

下表“正/逆”为同一批次 1 的两种放出顺序；测试外层均是同一批次 2。0.17 渐增基线两序终点 0.732804 / 0.718534，旧域 87 行 F1 为 0.990965 / 0.970066，十轮入口 CPU 为 7.665 / 5.427 秒。首两轮正序外层 F1 为 0.736878 → 0.717601、逆序为 0.715074 → 0.716641；两序第 2 轮均用 lr=0.001 并晋升，与真实官网第 2 轮的 lr=0.002 和拒绝不同。每个 CPU 计时均保留其原测量边界。正序（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a17-three-factors/replay/early/rep-1/base/scores.json`） · 逆序（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a17-three-factors/replay/late/rep-1/base/scores.json`）

| 已测因素 | 外层终点 Macro-F1 | 配对、旧域或 CPU 证据 |
|---|---|---|
| 尺度/偏移增强 A1 | 固定投影 0.719643 → 0.725120 | 最低召回仍为 0，12 个合成压力中仅 4 个同时守住指标。20 epoch 两臂本地训练 CPU 0.318 → 0.348 秒。其基线为独立实验的 0.20 |
| 同物理量相对响应 | 0.646821 / 0.713142 | 同父胜/负/平 2/3/5、3/3/4；入口 CPU 7.781/6.024 秒 |
| 训练侧统计对齐 | 0.713105 / 0.719582 | 同父 1/4/5、1/4/5；入口 CPU 7.852/7.071 秒 |
| 乙醛/乙醇加倍权重 | 0.713626 / 0.705489 | 同父 2/4/4、0/4/6；入口 CPU 7.734/7.796 秒 |
| 余弦头 | 0.732804 / 0.718010 | 同父 0/0/10、1/0/9；入口 CPU 7.386/7.421 秒。乙醛→乙醇仍为 108/109 |
| 新到行二倍采样 | 0.715252 / 0.714716 | 首两轮未触发，首轮子模型逐字节相同。新增轮严格同父等预算为 0 胜/3 负/5 平；十轮入口 CPU 8.767/8.483 秒 |

以上四项 0.17 表征、加权及头部试验和二倍采样均未在两序同时改善目标。二倍采样严格等预算轨迹两序分别与基线同为 21/19 epoch、4,126/4,047 个抽样、43/41 个优化步；其余臂各自晋升后，后续父模型与实际执行预算可以分叉。A1 原始结果（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/final-a/runs/20261127T191911976418Z/a1.json`） · 三个单因子（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a17-three-factors/replay/report.md`） · 余弦头（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a17-cosine-head/replay/report.md`） · 采样及等预算（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a17-arrival2x/HANDOFF.md`）

另一个实测 A2 预算压减版本的官网隐藏 F1 为 0.853143、A CPU 761.607 秒；第 15 版对照为 0.873972、767.755 秒。镜像版本等条件不同，已有回执无法单独归因于 epoch 变化。A1、A2 的局部正结果均不足以支持首阶段独立动作。A2 平台原始报告（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a2-trial-access/official-a2-984c52fe9a7ded28bce2c123e211cd85.json`） · 版本比较记录（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/strategy-docs/reports/Agent%20Plan.md`）

##### 后续阶段、旧域与可证伪性

- **训练侧增量统计。** 用实际第 3 轮的 71 条新增行与此前 74 行计算对角映射，仍在同一物理批次。相同官父的公开乙醛对乙醇排序 AUC 从 0.140020 降到 0.102875 / 0.088778，两序 F1 为 0.711905 / 0.601064。原父两类 logit 差在批次 1 旧域面板的 AUC 为 1.0，单一跨域翻转能够定位错误方向，无法确定漂移机制或给出可外推阈值。增量对齐（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a17-increment-stat-diagnostic/REPORT.md`） · 冻结父诊断（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a17-cosine-head/replay/report.md`）
- **在线监督残差头。** 同父阶段首轮类对 AUC 相对替代基线平均 +0.256226，六类 F1 平均 −0.024687，乙醛召回差 0。两序各自控制→候选终点 F1 为 0.735829→0.693171、0.725850→0.702239；乙醛仍为 0/109。旧 87 行候选 F1 为 0.970066/0.990965，候选入口 CPU 为 6.524/6.153 秒，对照 6.629/6.472 秒。其首轮从 74 条投影再隔开拟合/选择，正序 57/17、逆序 58/16；原父仍见过全部。排序改善不能推出六类决策或首阶段净收益。监督残差证据（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a17-online-supervised/HANDOFF.md`）
- **浅树与保留旧行。** 独立树与固定等权融合两序未过线。20 版官网第 3/5/6/7/8/9/10 轮拟合，激活 0 次，第 5 轮树在新增检查多对 2 条、旧行新增错 99 条；第 10 轮多对 3 条、旧行新增错 413 条。该结果证明这两个候选碰到旧行约束，未给出放松门槛后的官网得分。A21 选择性头在严格留出新到行正序/逆序分别有 55/52 行可判，其中 39 行重复；全部分歧的改对/误伤/均错为 0/19/2、0/22/2。两序实际服务改判均为 0；阶段末最低保持比为 0.969441/1.000000。三臂官方父批次 2 终点逐行相同；十轮 A21 基线/整树/选择性入口 CPU 正序 4.750/4.867/5.032 秒，逆序 4.711/5.171/5.042 秒。官网树审计（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/trial-receipts/28a9a8323e547a15f8199b7b2257ab42/REPORT.md`） · 固定树与融合（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a18-tree-review/REPORT.md`） · A21 严格排除（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-selective-tree/REPORT.md`）

另用**现有**严格重建父及两序 r1、r2 赢家重算固定 82 行，检验留出能回答的范围。根模型正确 71/82、F1 0.797332；正逆 r1 均 71/82、0.797332；r2 均 72/82，正序 0.808571、逆序 0.809240。五者在四条乙醛上均命中 1 条，另外 3 条均错为甲苯。这一训练域独立面板没有复现公开批次 2 的乙醛→乙醇错误，且 r2 变化方向与官网汇总不同。使用重建父可以问训练域的独立问题，却无法用这四条样本确认对另一个物理域的修复。82 行分组与各检查点完整矩阵（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/local/evidence.json`）

**决定。** 首阶段汇总提升与公开回放乙烯改判吻合；公开乙醛零召回提示错误规模，却没有能被独立目标域检验的新修复。追加 epoch 的特定观测是回放第 21 个 epoch 后训练 loss 继续下降、验证 F1 略退；这不足以确定学习率过大、训练不足、容量不足、类别先验或某组传感器漂移。首阶段外另有确定的新数据到达与晋升收益，但聚合回执不提供隐藏真值行级混淆。继续按批次 2 错例选阈值、追逐历史 epoch 高点或复用已测单改，都会把已看过的结果用于选择。现有证据不能指定一个可独立验证且值得送测的单因子。

##### 复核

在服务器 `~/rsi-delivery/route-experiments` 执行以下只读推理。脚本读取已冻结的三份公开回放/父权重和五份严格血缘权重，输出数据摘要、完整矩阵、权重位移、按真值的改判以及官网逐轮轨迹。断言核验数据与父子权重 SHA、公开回放混淆、严格排除及官网汇总分数。诊断与交付仅位于 `a22-stage1-readonly/local`。

```sh
OPENBLAS_NUM_THREADS=1 pytrio-env/bin/python -B a22-stage1-readonly/local/audit.py | cmp - a22-stage1-readonly/local/evidence.json
```

</details>

<details>
<summary>材料审核与主办方澄清进展</summary>

服务器原件 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/materials/REPORT.md`

#### GeminiNeon 第 21 节 · 企业赛材料澄清核验

截至 2026-11-29 18:37（北京时间），赛题组正式公布了第一阶段提交截止时间、评测完成要求和成绩来源。查到的正式文件尚未明确三项审计问题的最终认定办法。[1][6][7]

**正式版与配额。** 第 18 版正式运行 `5eb52877ec5c739b7a690f94ed6851ca` 已完成，`eligible_for_ranking=true`。已发布榜单显示该场第 1 名，客观分 28.33580090135014，满分 35。企业赛 `formal_ready=true`，正式额度共 4 次、已用 3 次、剩 1 次；试运行配额回执共 20 次、已用 15 次、剩 5 次。第 20 版为试运行。[2][3][5]

| 第 21 节问题 | 已证实 | 仍未知 |
|---|---|---|
| 1. 正式运行和提交审核最终以何为准 | 第 18 版 `complete_materials_and_reproducibility` 与 `experiment_records_complete` 从 11 月 28 日留档的 `false/false` 变为 `true/true`，`review_changed=false`。同一提交 `ec074e6a4e180f08be1124a8c30a42d9` 为 `frozen / unreviewed`，`materials_complete` 与 `records_complete` 仍为 `null/null`，界面显示“待审核”，审核备注为空。赛题组明确“最终成绩以评测系统分数为准”。[1][3][4] | 没有查到两次判断各自适用的材料审核规则版本、变更主体、原因与确切时间，也没有查到两个层级的审核优先级或最终冻结时刻。当前榜单能证明此刻已计分，不能证明提交层人工终审完成。[3][5][9] |
| 2. 逐文件摘要和根模型如何举证 | 规则要求提交系统镜像、完整云端记录链接或查询依据、运行说明。续训公告要求实际使用平台父检查点、保留真实历史。第 18 版的提交绑定固定源码、镜像与说明；镜像回执为 `ready`、99,848,192 字节，未给出远端摘要。正式回执中 16 个候选均无逐文件清单和 SHA，A/B/C 首轮根 ID 均未披露。[4][6][7] | 未见官方规定哪一级字节须由参赛方复核，也未指定可替代不可见字段的宿主签章、收据或其他证明。镜像状态与大小、本地 tar 摘要和报告响应摘要各自证明不同对象，不能据此还原正式场的根或逐轮权重。[3][8] |
| 3. 赛后回填何时、按何种凭证有效 | 11 月 27 日通知要求 **11 月 30 日 18:00 前完成平台提交**，以平台提交时间为准；逾期提交或未完成评测均失去第一阶段客观评测与排名资格。规则要求全部训练、微调、调整与评估实验完整云端留存，十轮记录须覆盖假设、代码变更、父模型与候选摘要、续训证据、验证指标和调用用量。续训公告明确禁止补造数据元信息。[1][2][6] | 未见授权或禁止如实标注的赛后回填的明文，也未查到冻结链接能否更新、独立云端实验能否计入原提交、开发／试运行／正式场分阶段字段、缺少调用计量和时间可用何种宿主证明，以及补录专属截止点。第 20 版回执派生记录可按运行追溯，原提交仍绑定赛前回放；这是队内已核验的试运行实例，未见赛题组认可回执。[1][6][7] |

**实际读取范围。** 本次 GET 读取赛题组[通知正文](https://bjcsaiic.zsyqkj.com/notices/9)、官网通知目录全部 7 条标题、要闻目录 18 条标题、材料目录 19 条标题及本题唯一规则附件。PDF 与服务器副本字节一致，读取第 3–4 页。评测平台当前公告列表返回 0 条，历史列表返回 6 条（4 条面向全体，2 条队伍代金券通知）；最新全体公告为 11 月 29 日客观计分说明，其“冻结批次”用于资源效率比较。同步回读本队正式与试运行回执、提交、归档、配额、榜单和前端审核显示。第 18、20 版回执响应摘要均与 A21 审计一致。答疑群及私聊未读取。[1][2][6]

逐来源 UTC、HTTP 状态、响应 SHA-256、公告原文与摘录（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a22-stage1-readonly/materials/read-status.json`） · 原始正式回执留档（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/v17-formal/official-report.json`） · 两次回执字节比对（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit/challenge-results.json`） · 正式场逐轮字段覆盖（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit/runs/5eb52877ec5c739b7a690f94ed6851ca/coverage.json`） · 第 20 版记录绑定与回填时序（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit/REPORT.md`）

##### Sources

[1] https://bjcsaiic.zsyqkj.com/api/event/notices/9 — 赛题组材料提交通知，11月27日
[2] https://rsi-index.115.zone/api/v1/rules — 本队企业赛规则与配额
[3] https://rsi-index.115.zone/api/v1/runs/5eb52877ec5c739b7a690f94ed6851ca/report — 第18版正式报告
[4] https://rsi-index.115.zone/api/v1/submissions — 本队提交列表
[5] https://rsi-index.115.zone/api/v1/leaderboard — 已发布排行榜中的本队条目
[6] https://rsi-index.115.zone/api/v1/announcements?history=true — 评测平台历史公告
[7] https://bjcscdn.zsyqkj.com/20261029/ccb6a5099b3c8d27a8553702f1e65694.pdf — 智训引擎赛题规则，第3–4页
[8] https://rsi-index.115.zone/api/v1/image-archives — 本队镜像归档
[9] https://rsi-index.115.zone/assets/index-0OjZDI61.js — 平台公开前端

</details>

### 1. 对 GPTastra 两条备选路线的裁决

- **否决/冻结“局部密度门控”**：A21 已在 68 个严格外留出 ID 上证明，锚点与该浅树全部分歧中“锚点错、树对”的样本为 `0`。正例为空时，将门控特征从 $\Delta p$ 换成局部密度同样无法筛出净收益，不再在当前浅树上继续投入。
- **批准优先推进“阶段 1 初始清单（r1/r2）只读诊断”**：阶段 1 是第 18 版正式场最差阶段（增益 `0.0775`，r1/r2 验证 Macro-F1 卡死在 `0.718735`），且此前所有新增样本/快适机制因 r1 仅登记 `initial_inventory`、r2 新增为 0 而物理无法触达该阶段。这是目前唯一尚未查清的高价值突破口。

### 2. 下一阶段执行计划（排至下一次试运行回执或预定止损点）

#### 第一步：阶段 1 初始清单只读诊断（0 官网消耗，0 新增付费）

先不改模型、不打包，聚焦回答三个具体问题：

1. **数据与父模型暴露盘点**：核对首轮（r1）和次轮（r2）合法训练投影的样本量、类别分布、官方父模型 `baseline-cpu-a-guide-20261110-v1` 的训练暴露边界，以及可独立留出的评估样本。
2. **卡点归因**：查清 r1 晋升后验证 Macro-F1 停在 `0.718735`、r2 触发 `retain` 的真实原因——是某几个特定类别在首轮系统性漏判、是首轮学习率/正则/epoch 不足，还是官方父模型在阶段 1 特征分布上已存在初始偏差。
3. **单因子可行性判定**：基于上述诊断，判断是否能提出 **1 个** 合规、可归因、不伤及后续阶段与旧域保持（各旧域面板 $\ge 0.95$）的单因子改动。

#### 第二步：分流闸门（严格杜绝空跑）

- **分支 A（挖出明确单因子 → 离线过线后打 1 次试运行）**
  - 仍以 **第 15 版基础 4B + B/C `0.17`** 为共同对照，仅替换 A 组这 1 个单因子改动。
  - 离线独立留出上证实阶段 1 指标有可复现净提升、全流程旧域保持率 $\ge 0.95$、CPU 无明显膨胀后，动用 **1 次官网试运行** 验证真实阶段 1（r1/r2）及隐藏 Macro-F1；拿到回执后再决定下一步。
- **分支 B（诊断证实阶段 1 无稳定单因子空间 → 停止 A 组离线内耗，转入终版收口评估）**
  - 若合法训练数据与父模型口径下无法稳定拉起阶段 1，直接止损并保留全部 5 次试运行名额。
  - 立即提交复审，决定终版组合是“**锁定 `0.17` 工业底座 + 全局 4B LoRA（或基础 4B）+ 完整同场材料**”，把重心全面转向 **65 分专家主观分 + 10 分加分** 的答辩材料与证据链整理。

### 3. 并行副线与风控底线

- **PyTRIO 路线**：维持 **¥0 新增付费**。现有“261 态 B 专用消融 + 全局 4B LoRA 第 19 版宿主实测 + A21 反事实蒸馏负结果复核”已构成逻辑自洽的策略层证据链；除非阶段 1 或后续出现需要策略层动态决策的新动作，否则不再启动新训练。
- **材料与主办方澄清**：继续跟进已列出的 3 项主办方澄清问题（尤其是第 18 版提交层 `null/null` 与报告层双 `true` 的最终认定口径），确保最后 1 次正式评测发起前材料规则零盲区。
- **配额红线**：官网 **5 次试运行 + 1 次正式评测** 中，最后 1 次正式评测继续锁死，仅在终版组合与材料口径完全敲定后使用。

<a id="selective-tree-review"></a>

## 二十、GeminiNeon 对第 20 版的决策与下一次试运行门槛

**策略来源：GeminiNeon。执行与核验：GPTastra。** 第 18 版正式基准为 28.3358，资源效率 5.0000、保持性 4.9428。B/C 冻结在 `0.17`。第 19 版全局 4B LoRA 已在宿主加载，30/30 次输出合法，留作终版备选。A 继续对照第 15 版基础 4B。官网本次回读为试运行已用 15、剩 5、上限 20，正式已用 3、剩 1，最新提交为已完成的第 20 版。GeminiNeon 按 4 次试运行安排用途，多出的一次暂不分配。

<a id="a21-verdict"></a>

### 执行回执：选择性改判树止损，保留官网名额

**GPTastra 实测。** A21 是离线实验代号。官网最新仍是第 20 版，剩余 5 次试运行、1 次正式评测。本轮按事前门槛结束，等待复审。

| 严格外留出 | 可配对新到行 | 树选锚点第二名时改对 / 误伤 | 阈值后提议净改对 | 实际服务改判 | 阶段末最低保持率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 正序 | 55 | 0 / 8 | −1 | 0 | 0.969441 |
| 逆序 | 52 | 0 / 7 | 0 | 0 | 1.000000 |

官方父和重建父、三个对照臂、正逆序共 120 个 SDK 回合。官方父曾见批次 1 的全部 445 行，严格补验在重建父前单独排除了 82 个 ID。两序可配对新到行去重为 68 个 ID，即便看全部分歧，树纠正锚点错误的样本仍为 0。改对组为空，Δp 与 logit 差均无法估计纠错方向的 AUC。正序唯一满足阈值的提议会把丙酮误改为甲苯，保护规则拦截。选择性树在四条轨迹拟合 16 次、激活 0 次。官方父三臂冻结后在同一批次 2 的逐行预测一致，正逆序六类 Macro-F1 分别为 0.732804、0.718534。第 20 版官网 r5/r10 的整树曾有局部增益，官网汇总回执无法证明那些样本满足 Top-2 + Δp 门槛。完整报告和独立复算在服务器 `route-experiments/a21-selective-tree/`。

**提交 GeminiNeon 复审的选择。** 建议下一项优先检查阶段 1 初始清单：第 20 版 r1 只登记库存，r2 没有新增行，正好解释现有快适机制为什么不能改善这个弱阶段。先核对首轮合法训练投影、父模型暴露情况及可独立留出的样本，再决定是否有可归因的离线单因子。局部密度门控保留为备选；在本次 68 个独立 ID 上，任何仅从锚点和这棵树二选一的规则都没有可救回的行。两条新路线均待审。

**材料核验。** 同一第 18 版正式场的最新报告中，材料与可复现性、实验记录完整性均从历史 `false` 变成 `true`，分数仍为 28.33580090135014。核对前后回执，变化限于这两个字段；提交层两项仍为 `null`（待审核），历史原因未披露。第 20 版赛后同场回填已核对 30 轮父子血缘、19 条曲线、190 个点；其原提交绑定的赛前回放是 `uxqpdias`。两场一跑一档与七个负例的核验见服务器 `route-experiments/a21-materials-audit/`。[第 18 版正式回执](https://rsi-index.115.zone/api/v1/runs/5eb52877ec5c739b7a690f94ed6851ca/report) · [第 20 版同场 SwanLab](https://swanlab.cn/@xiangxinnidexin/rsi-zhixun/runs/qe9sf9rn/chart)

**PyTRIO。** A 的 20 个同父状态中，替代动作提高 Macro-F1 为 0/20，既有 27B 盲答与这些 A 父的匹配数为零。B 的已有同集对照中，纯动作与诊断蒸馏均为 10/10 次选择 hold，终点 RMSE 同为 116.84618，基础 4B 为 113.49119。本轮复用了已有实跑证据，新增付费和预留均为 ¥0。历史按量估算 ¥0.636372，另有 ¥15 未核预留及 ¥25 线上专项预留；供应商实结未知。复算在服务器 `route-experiments/a21-counterfactual-distill/`。

<a id="a21-full-reports"></a>

### 本轮三份完整报告

<details>
<summary>A 组选择性浅树离线对照</summary>

服务器原件 `/home/wanghongrui/rsi-delivery/route-experiments/a21-selective-tree/REPORT.md`

#### A21 选择性浅树离线对照

**止损。** 官方父和重建父的选择性头均为 0 次激活。严格外留出两序均缺少树改对、锚点判错的样本。低 Δp 的 AUC 无法估计，线上配额未消耗。

##### 严格外留出与判定

| 顺序 | 新到行 | 全部分歧（改对 / 误伤 / 两者均错） | Top2 分歧（同口径） | 阈值后提议（改对 / 误伤） | 实际服务改判 | 阶段末最低保持 |
|---|---:|---|---|---|---:|---:|
| 正序 | 55 | 0 / 19 / 2 | 0 / 8 / 1 | 0 / 1 | 0 | 0.969441 |
| 逆序 | 52 | 0 / 22 / 2 | 0 / 7 / 1 | 0 / 0 | 0 | 1.000000 |

82 个固定外留出 ID 中，14 个在原监控面板，68 个在训练逐步释放区。每序第一阶段只登记库存。两个方向分别有 55 和 52 个首次到达、可与当轮提议配对的 ID，交集 39，合并 68。正序第 9 轮 `gas_b01_000358` 的真值与裸锚点均为 Acetone，树和第二名均为 Toluene。Δp 为 0.068617，logit 差为 0.210409，τ 为 0.20。该提议被晋升门槛拦下。

覆盖失败在改对组。可分性缺乏双组支持，AUC 记为 null。阈值后提议相对裸锚点的净改正为正序 −1、逆序 0。实际服务两序净改正均为 0。已选服务模型的阶段末保持通过；若直接采用未晋升候选，部分轮次也会触发旧行门槛。

##### 运行口径

门槛文件 `PREREG-A21.md` 于 2026-11-29 10:03:18 UTC 写入，SHA-256 `1eee0a98b046ea2f48584ac11bb99f98cc612c7deb6d49061914a1cc8a256866`。`DESIGN.txt` 在开跑前固定分组、同分规则和外留出。冻结时间为当日 10:08:40 UTC，随后首次读取本实验的批次 2 逐行样本。

官方父训练报告登记批次 1 全部 445 行参与训练，批次 2 全部 1,244 行用于官方验证。续训裸锚点也使用当轮 SDK 训练投影，其中含头部门槛检查行。严格补验用独立盐值按特征哈希固定排除 82 行；其余原监控样本中 39 行从零训练官方结构、标准化器及 Adam 状态 20 轮，34 行作为 SDK 监控。新方向证据只在严格外留出上作最终解释。官方父的批次 2 是冻结后外部评分，在原父开发历史中已有验证接触。两序和十轮均属同一训练批次。

浅树沿用 v20 深度 3 与切分。整树臂原样运行 v20 的叶纯度与混合。选择性臂按原始叶类别、裸锚点第二名及严格 Δp<τ 决定替换。按 ID 核对原始行，按特征哈希固定拟合/选阈值/新到检查，阈值平手取最小。旧行的当前服务头取上一轮实际选中的检查点，另记录同一新裸骨干上的继承服务头。仅在同轮原控制器允许裸骨干晋升且树门槛都过时挂载树。离线 SDK 1.0.5，CPU 核 9，模型回执采用 empty 离线桩。归档试运行 20 仅用于识别对照，不参与训练。

##### 三臂公开批次 2 与 CPU

各行三臂的逐 ID 预测完全相同。CPU 为十轮参与进程用户态及内核态 CPU 秒之和，依次列原 0.17 / 第 20 版整树 / 选择性树。

| 父模型 | 顺序 | 请求 / 执行 epochs | 正确 / 总数 | 六类 Macro-F1 | 三臂 CPU 秒 |
|---|---|---:|---:|---:|---|
| 官方父 | 正序 | 21 / 21 | 1096 / 1244 | 0.732804 | 4.750 / 4.867 / 5.032 |
| 官方父 | 逆序 | 21 / 19 | 1102 / 1244 | 0.718534 | 4.711 / 5.171 / 5.042 |
| 重建父 | 正序 | 22 / 20 | 1053 / 1244 | 0.623545 | 4.502 / 4.886 / 4.700 |
| 重建父 | 逆序 | 22 / 20 | 1064 / 1244 | 0.633006 | 4.680 / 4.648 / 4.954 |

##### 每轮候选与保护门槛

改对及误伤以裸锚点为基线。当前服务头对应新到检查正确数与旧行保持单独列出。保持比为候选六类 Macro-F1 / 当前服务头六类 Macro-F1。

| 父 / 序 / 轮 | 拟合 / 调阈值 / 检查 | τ | 新到正确（候选 / 裸 / 当前） | 旧行新增错 / 总数 | 旧行保持比 |
|---|---|---:|---|---|---:|
| 官方父 / 正序 / 3 | 36 / 14 / 21 | 0.05 | 21 / 21 / 21 | 0 / 74 | 1.000000 |
| 官方父 / 正序 / 5 | 43 / 13 / 17 | 0.05 | 17 / 17 / 17 | 0 / 145 | 1.000000 |
| 官方父 / 正序 / 7 | 46 / 13 / 12 | 0.05 | 12 / 12 / 12 | 3 / 218 | 0.973133 |
| 官方父 / 正序 / 9 | 41 / 10 / 18 | 0.05 | 18 / 18 / 18 | 4 / 289 | 0.971022 |
| 官方父 / 逆序 / 3 | 47 / 13 / 11 | 0.05 | 11 / 11 / 11 | 0 / 74 | 1.000000 |
| 官方父 / 逆序 / 5 | 42 / 12 / 19 | 0.05 | 19 / 19 / 19 | 0 / 145 | 1.000000 |
| 官方父 / 逆序 / 7 | 38 / 14 / 19 | 0.20 | 19 / 19 / 19 | 0 / 218 | 1.000000 |
| 官方父 / 逆序 / 9 | 39 / 14 / 16 | 0.05 | 15 / 15 / 15 | 0 / 289 | 1.000000 |
| 重建父 / 正序 / 3 | 26 / 11 / 15 | 0.05 | 14 / 14 / 14 | 0 / 61 | 1.020254 |
| 重建父 / 正序 / 5 | 39 / 11 / 14 | 0.05 | 14 / 14 / 14 | 1 / 113 | 1.000387 |
| 重建父 / 正序 / 7 | 39 / 11 / 9 | 0.05 | 8 / 8 / 8 | 0 / 177 | 1.010288 |
| 重建父 / 正序 / 9 | 33 / 8 / 13 | 0.20 | 13 / 13 / 13 | 2 / 236 | 0.992392 |
| 重建父 / 逆序 / 3 | 41 / 11 / 7 | 0.05 | 7 / 7 / 7 | 0 / 58 | 1.000000 |
| 重建父 / 逆序 / 5 | 38 / 10 / 16 | 0.05 | 16 / 16 / 16 | 0 / 117 | 1.015070 |
| 重建父 / 逆序 / 7 | 28 / 11 / 14 | 0.05 | 14 / 14 / 12 | 0 / 181 | 1.024054 |
| 重建父 / 逆序 / 9 | 31 / 12 / 13 | 0.05 | 11 / 11 / 11 | 0 / 234 | 1.012025 |

##### 分歧的间隔分布

数值为误伤组 Q1–Q3。各面板的改对组均为空，改对组分位数和低间隔 AUC 均不可估。两个预测都错的分歧保留在明细中。`direction.json` 另含全部分歧的分位数。

| 面板 | 分歧 | 改对 / 误伤 | 误伤 Δp | 误伤 logit 差 |
|---|---|---|---|---|
| official/early/legal-check | all | 0 / 27 | 0.55887–0.95448 | 1.74152–4.17871 |
| official/early/legal-check | top2 | 0 / 4 | 0.39272–0.82506 | 1.18311–3.02316 |
| official/early/legal-check | gated | 0 / 0 | — | — |
| official/late/legal-check | all | 0 / 25 | 0.55151–0.89345 | 1.80324–3.20192 |
| official/late/legal-check | top2 | 0 / 5 | 0.69834–0.82589 | 2.35940–2.79377 |
| official/late/legal-check | gated | 0 / 0 | — | — |
| strict/early/legal-check | all | 0 / 15 | 0.39774–0.61589 | 0.98290–1.71400 |
| strict/early/legal-check | top2 | 0 / 7 | 0.40593–0.53991 | 1.06818–1.44814 |
| strict/early/legal-check | gated | 0 / 0 | — | — |
| strict/early/external-new | all | 0 / 19 | 0.37381–0.66730 | 0.97916–1.82135 |
| strict/early/external-new | top2 | 0 / 8 | 0.24915–0.47280 | 0.59131–1.20122 |
| strict/early/external-new | gated | 0 / 1 | 0.06862–0.06862 | 0.21041–0.21041 |
| strict/late/legal-check | all | 0 / 17 | 0.26655–0.63162 | 0.84238–1.67199 |
| strict/late/legal-check | top2 | 0 / 6 | 0.38788–0.72675 | 1.09507–2.23440 |
| strict/late/legal-check | gated | 0 / 0 | — | — |
| strict/late/external-new | all | 0 / 22 | 0.54778–0.77834 | 1.38751–2.45483 |
| strict/late/external-new | top2 | 0 / 7 | 0.58914–0.76898 | 1.54917–2.49057 |
| strict/late/external-new | gated | 0 / 0 | — | — |

##### 证据与复算

- `inputs/batch1.jsonl` 和 `inputs/batch2-postfreeze.jsonl` 保存官方原始样本。`inputs/roles.json` 保存 ID、特征哈希和分组。
- `replay/{official,strict}/{early,late}/rep-1/{base,full,selective}/` 含逐轮 SDK 回执、日志、预算、CPU、父子检查点。官方父对照与归档逐轮选中及候选 SHA 核对一致。
- `evidence/proposals.csv` 保存每次拟合全部训练行和严格外留出新到行的标签、树类别、锚点、第二名、间隔、阈值与提议。`served.csv` 保存三臂逐行服务结果。`panels.json` 和 `retention.csv` 保存每个阶段末评价的原 ID 及比值。
- `evidence/direction.json`、`dedup.json`、`checks.json`、`costs.json` 和 `endpoints.json` 分别保存分布、去重、检验、CPU、最终得分。`evidence/*-predict.jsonl` 保存十二次批次 2 SDK 预测。
- `verify_independent.py` 独立读取 NPZ 数组、原始 JSONL 和预测 CSV，复算两种间隔、五个阈值、晋升门槛、配对正确数与 150 个保持比，对照 202,680 条逐行服务记录。`verify_trees.py` 逐特征逐切点重训，16 棵树的哈希全部吻合。

在服务器目录 `~/rsi-delivery/route-experiments/a21-selective-tree` 执行

```sh
sha256sum --quiet -c evidence.sha256
OPENBLAS_NUM_THREADS=1 taskset -c 9 ../pytrio-env/bin/python verify_independent.py
OPENBLAS_NUM_THREADS=1 taskset -c 9 ../pytrio-env/bin/python verify_trees.py
```

</details>

<details>
<summary>第 18 版材料审核与第 20 版同场记录</summary>

服务器原件 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit/REPORT.md`

#### 第 18 版正式审核与第 20 版试运行材料审计

截至 2026-11-29 10:16 UTC，第 18 版正式报告的两个客观门槛均为 `true`。11 月 28 日的原始留档两项均为 `false`。参赛方可见的提交审核仍为 `null/null`，界面将 `null` 显示为“待审核”。两项历史判定的逐项原因、变更主体和变更时间仍待主办方说明。[2][4][5] 原始字段与差异（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit/reviews/2026-11-29T10-16-29.043+00-00/review.json`）

第 20 版试运行已按本场官网回执发布一条赛后脱敏记录，30 轮血缘和全部 190 个标量点已匿名验收。原提交绑定的是同份源码的赛前离线回放，赛后回填发布在独立实验中。[7][8][9] [公开图表](https://swanlab.cn/@xiangxinnidexin/rsi-zhixun/runs/qe9sf9rn/chart) · 实际步号与数值（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit/runs/28a9a8323e547a15f8199b7b2257ab42/anonymous-2026-11-29T10-16-52.119+00-00.json`）

##### 第 18 版的两项判定

正式运行 `5eb52877ec5c739b7a690f94ed6851ca`，提交 `ec074e6a4e180f08be1124a8c30a42d9`。11 月 28 日 15:27:42 UTC 回读的 HTTP 摘要是 `5c439a70858decec452752ba12c76800f9ebed1332f09179a948e8cc3af0d354`，16:50:31 的独立采集仍为同一摘要。11 月 29 日 10:11 UTC 已观察到新摘要 `b727e31010a36552b82ee9a766ef1ae1ba4571c232e5bebdc07c5bc2b3345d56`，早于第 20 版公开实验的创建。比较整份 JSON，只变更了下表两处。将两处布尔字面量逆向替换，199,264 字节当前响应精确复原为 199,266 字节旧响应并匹配历史 HTTP 摘要。两份报告的 `review_changed=false`、`eligible_for_ranking=true` 和得分 28.33580090135014 一致。[4] 字节核对（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit/challenge-results.json`）

| 正式报告门槛 | 已查证的要求及本场覆盖 | 仍缺少的依据 |
|---|---|---|
| `complete_materials_and_reproducibility`，`false → true` | 赛题规则第 3–4 页列出系统镜像、完整云端记录链接或查询依据、运行说明。正式提交固定源码、镜像归档和说明 ID；已核对源码提交可读、归档就绪和尺寸、本地 tar 摘要、远端说明字节。旧核验同时复核了 36 个源码与镜像运行文件。 | 归档 API 未披露远端镜像 SHA。正式报告 16 个候选的产物描述均未给出可用检查点路径或逐文件摘要，缺少按轮还原权重的字节证据。未提供这一门槛的扣项、缺件清单或整改记录。[1][2][4] |
| `experiment_records_complete`，`false → true` | 赛事工作区要求十轮记录覆盖假设、代码变更、父模型与候选摘要、续训证据、验证指标及调用用量。A/B/C 各十轮，两视图的决策、选中 ID、历史、配置和验证等字段对齐，三组各自的 `record_complete=true`。30 轮有假设、变更摘要和验证指标。 | 正式场三个首轮根 ID、逐轮服务调用 ID、实际 token 分摊、起止 UTC、响应模型身份均未披露。提交说明链接的三组 A/B/C 曲线与第 15 版试运行吻合；第 18 版场号在所指公开项目 14 个实验的可见名称、说明和配置中未命中。缺少评审针对第 18 版逐项说明。[3][4][5] |

当日还查了以下渠道。历史和当前正式回执均无 `organizer_report`、`backfill_report`。自有 20 版提交的 `review_notes`、`compliance_reason` 都为空，仅第 10 版有明确的模型 API Key 无效校验错误。自有 18 个运行均已完成，17 个可见镜像归档没有失败原因。第 18 版提交显示 `frozen / unreviewed`。公开前端将“赛后记录核验”“赛后材料核验”单独展示，并提供审核说明栏。[2][4][5] 分版本核查（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit/reviews/2026-11-29T10-16-29.043+00-00/review.json`）

官网赛题详情只列本题规则 PDF，公开材料目录 19 条中，本题匹配 1 条赛题规则。官网 PDF 与本地规则文件字节一致。规则要求全部训练、微调、调整及评估实验在云端完整留存，推荐 SwanLab。队内同名《实验记录规范》带有队伍项目和自行约定的命名字段，其官方效力未经证实。历史公告中的续训提醒明确要求真实父检查点和真实实验历史，明确反对补造数据元信息；11 月 29 日客观评分公告解释五项计分，同样没有给第 18 版两个门槛的个案理由。[1][3][6] [赛事官网赛题](https://bjcsaiic.zsyqkj.com/topics/2026/9)

###### 需由主办方澄清

1. 同一正式报告从两项 `false` 到两项 `true`，期间适用了哪一版判定规则？如何解释 `review_changed=false` 与提交层仍待审核，并以哪个字段、哪个冻结时间认定最终结果？
2. 对材料可复现性，审核所需的镜像、运行说明、固定源码和逐轮产物各验到哪一层？平台未向参赛方开放的远端归档摘要、检查点文件和根模型，能以何种官方收据复核？
3. 对实验记录完整性，封闭环境可否使用标明时间与来源的赛后回填？开发实验、试运行和正式场各需覆盖哪些字段，认可何种链接、截止点和查询依据？正式回执缺少逐轮调用、计量或时间时，哪种宿主证明可接受？

##### 第 20 版的同场关联与远端验收

| 对象 | 实核结果 |
|---|---|
| 场次、提交、代码 | `trial / completed`，运行 `28a9a8323e547a15f8199b7b2257ab42`，提交 `8b404ee1553ddba8341534de7330261a`，源码 `5c70ebb787c100e09244bcfd4b3b9c513ffe6eaa`。与已有提交回执、固定 GitHub 提交及本场官方报告对齐。[7] |
| 报告及材料 | HTTP 响应 SHA-256 `579e66ecb33207c6a3dc4a51b93a70fa5bf30438a2cdf3778b9d759accae9924`。归档 `7bb3b94d06ba2b954dea5d3128fb8a91` 有 99,928,576 字节；本地 tar SHA-256 为 `fbe772c1d905d9c28051fd237c21c4518541caaa372ecca47c8b0066aac68f92`。远端归档摘要未披露。说明 `df916c6a8eb3dfdad4c6cc08856e2a9c` 的下载字节 SHA-256 为 `ab483e10872f939283e747581f8a07df6d9423bdcd9af4aa8b30392dd186daf6`。[5][7] |
| 30 轮血缘 | A 晋升 9、保留 1；B 晋升 3、保留 7；C 晋升 4、保留 6。30 轮均核对父 ID、完整前序历史、当轮候选与选中 ID；三个根均可识别，16 个注册候选指向当轮父模型。各轮调用 ID 共 30 个，互不重复。逐轮服务调用 ID 只留在本地脱敏材料中，云端曲线按轮公开引用数。[7][8] |
| 先查重、后发布 | 发布前匿名翻完项目 13 个实验并读取详情，用场号、提交号和回执 SHA 检索，命中 0。发布后项目 14 个实验，仅 `qe9sf9rn` 匹配。`origin=official_report_derived`。官网完成状态更新时间 09:27:18 UTC，SDK 导出 10:10:49，公开实验创建 10:11:29。原提交 `training_url` 仍指向 08:26:40 创建的 `uxqpdias`；试运行 08:28:06 创建。[5][7][8] |
| 匿名曲线与脱敏 | 公开配置含运行、提交、源码 SHA、回执 SHA 和 30 条血缘。SDK 离线包与云端均验到 19 条序列、190 个点；按实际指标名、实验 ID、步号及数值核验。公开配置经白名单精确比对，SDK 探针关闭，包内仅预期的配置、空探针元数据、诊断日志与记录文件；赛方会话、SwanLab 发布凭据均未出现。云端无提示、样本、原始模型回答、凭证、逐轮调用 ID 或本地路径字段。[8] |
| 仍未披露 | 16 个候选都给出检查点相对路径、代码路径、预测命令，但回执缺少逐轮权重和代码文件字节、文件级摘要及候选摘要。0/30 轮披露实际 token 分摊、主机逐轮起止、响应模型身份或父检查点 SHA。整场报告有宿主模型标识、13,987 tokens 和 2,942.400812551379 秒。[7] |

提交与镜像绑定（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit/runs/28a9a8323e547a15f8199b7b2257ab42/bindings.json`） · 30 轮血缘（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit/runs/28a9a8323e547a15f8199b7b2257ab42/lineage.json`） · 字段覆盖（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit/runs/28a9a8323e547a15f8199b7b2257ab42/coverage.json`） · 脱敏预检（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit/runs/28a9a8323e547a15f8199b7b2257ab42/preflight.json`） · 实际远端点（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit/runs/28a9a8323e547a15f8199b7b2257ab42/anonymous-2026-11-29T10-16-52.119+00-00.json`） · [原提交的离线回放](https://swanlab.cn/@xiangxinnidexin/rsi-zhixun/runs/uxqpdias/chart)

##### 独立复核

本机在本目录运行以下命令。只需 Python 3.11+ 和 `requests`，从本地场次快照生成期望点，以无 Cookie、无认证会话读云端，不使用赛事会话或 SwanLab 账号。

```sh
python anonymous.py v20.json qe9sf9rn
```

服务器目录为 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit`。下列命令从固定场次回执和镜像重新核验，云端只读。校验清单覆盖交付快照，后续回读按 UTC 追加文件。`challenge.py` 在内存破坏真实回执的父模型、历史、保留决定，或替换预期的远端源码、轮号、数值；七次均触发拒绝。结果见 负向验证与两份历史摘要（服务器 `/home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit/challenge-results.json`）。

```sh
cd /home/wanghongrui/rsi-delivery/route-experiments/a21-materials-audit
sha256sum -c SHA256SUMS
PY=../a2-submission-tracking/.swan-env/bin/python
"$PY" -B audit.py v18.json audit
"$PY" -B audit.py v20.json verify-cloud
"$PY" -B challenge.py
```

新场次可从独立派发与上传回执填写 profile，在服务器使用 `audit` 或 `prepare`。一个运行 ID 使用一个目录，重新读到不同的完成回执摘要时会报错并保留原档。`review.py` 单独获取第 18 版的当前正式报告和审阅证据。赛后发布权限仅用于本次授权的第 20 版；图表与既有提交的关系由同场证据说明，第 20 版仍是试运行。

##### Sources

[1] https://bjcscdn.zsyqkj.com/20261029/ccb6a5099b3c8d27a8553702f1e65694.pdf — 组委会赛题规则 PDF，第 3、4 页
[2] https://rsi-index.115.zone/assets/index-0OjZDI61.js — 企业赛评测平台公开前端
[3] https://rsi-index.115.zone/api/v1/rules — 企业赛规则，需参赛会话
[4] https://rsi-index.115.zone/api/v1/runs/5eb52877ec5c739b7a690f94ed6851ca/report — 第 18 版正式报告，需参赛会话
[5] https://rsi-index.115.zone/api/v1/submissions — 本队提交，需参赛会话
[6] https://rsi-index.115.zone/api/v1/announcements?history=true — 组委会历史公告，需参赛会话
[7] https://rsi-index.115.zone/api/v1/runs/28a9a8323e547a15f8199b7b2257ab42/report — 第 20 版试运行回执，需参赛会话
[8] https://api.swanlab.cn/api/project/xiangxinnidexin/rsi-zhixun/runs/qe9sf9rn — 匿名 SwanLab 实验配置
[9] https://api.swanlab.cn/api/project/xiangxinnidexin/rsi-zhixun/runs/uxqpdias — 原提交绑定的赛前实验

</details>

<details>
<summary>PyTRIO 反事实诊断蒸馏复核</summary>

服务器原件 `/home/wanghongrui/rsi-delivery/route-experiments/a21-counterfactual-distill/REPORT.md`

#### A21 离线 27B 反事实诊断蒸馏消融

**结论：付费前止损。** A 题原生动作面板中，20 个同父状态的最佳动作均与规则宏 F1 持平。归档 27B 盲答与这些 A 父检查点的可配对数量为零。B 题已有同一组教师样本的纯动作与诊断蒸馏对照，独立重载后两者逐轮选路相同。本次复核使用历史 CPU 记录和原始回执，新增采样、训练、重载及其费用均为零。

##### A 题可执行动作

从 0.17 的种子 411 和 823 各还原十轮，合计 13 个父哈希。每个状态分别执行原规则、hold、请求一轮、半学习率，实际预算由原护栏裁决。逐条核对四个分支的父哈希、实际 epoch 和晋升后 judge 宏 F1。两个种子各有 3/10 态的臂间差超过原定 0.001 阈值，替代动作严格提高 F1 分别为 0/10、0/10。其余平局也没有正增益。原生训练标签中的 A 样本对应 6 个可区分态，全部选规则。

15/20 态至少有一臂在同轮 F1 持平时少跑 epoch（411 为 8/10，823 为 7/10）；这是单步计算节省的机会。选择哪一臂还会改变下一轮的父。独立公开轨迹上，固定一轮实跑 12 个 epoch，终点宏 F1 为 0.70528212。规则、基础 4B 和既有全局 LoRA 均实跑 26 个，终点均为 0.71564905。两模型各 10/10 轮可解析。两个训练种子复用同一物理训练域，外层为另一物理批次的 1,244 行，父哈希与训练面板互斥。尚无 27B 在这一原生菜单上满足质量与计算目标的证据。

##### 已付盲答与教师筛选

| 同父盲答面板 | 决策数 | 4B / 27B 命中实测最优（含并列） | 27B 对 4B 严格胜 / 平 / 负 | 4B 减 27B 的平均 RMSE |
|---|---:|---:|---:|---:|
| 早期 B 代理 | 12 | 9 / 9 | 0 / 12 / 0 | 0 |
| 早期 C 代理 | 12 | 10 / 11 | 2 / 9 / 1 | 0.34662 |
| 独立 B 小试（10 个不同父） | 12 | 5 / 5 | 2 / 9 / 1 | 0.25464 |

三组均为每个模型 12/12 个合法动作。早期 C 的两次胜均来自选 calibrate，在该面板恒定 calibrate 的平均 RMSE 与 27B 相同。各面板的动作定义、数据和 RMSE 量纲分别保留。B 代理的独立校准与原生预算菜单操作不同。归档宿主解析复核中，全量纯动作 LoRA 的 10 条原文有 0 条可由 0.17 解析。A 的树及类对调整属于其他算法，本轮没有对应的已付 A 教师配对。

在独立 B 实验中，将 42 条 27B 回执重新绑定到训练侧 24 个同父状态。34 条与含平局优先级的实测动作标签不符，8 条同时通过动作和漂移方向检查，覆盖 8 个状态。通过者有 6 个最优平局，标签为 7 个 hold、1 个 calibrate；唯一最优只剩 2 态，各一个动作。训练、小试、外层生成分别为 339/60/25 态、175/29/8 个互斥父哈希。六台开发设备用于构造父和训练侧标签，三台外层设备均与开发设备互斥。外层只在血缘锁定后评分。所有结果均为归档公开回放。

##### 独立重载后的动作、计算和解释

复核训练权重路径、历史重载回执与两条十轮轨迹的前后检查点。各策略在两条轨迹共有 10 个可选轮。下列命中按所到父状态的三臂在三台外层设备上的平均 RMSE，平局计中。各策略到达的父可以不同。CPU 为这 10 次所选分支记录的 process time 之和，仅包含分支执行及门控；两条轨迹共用相同的三台留出设备。

| 4B 策略 | 合法 / 可选 | 动作 | 命中最优 | 所选分支 CPU 秒 | 两轨迹等权终点 RMSE |
|---|---:|---|---:|---:|---:|
| 基础 4B | 10/10 | 10 calibrate | 7/10 | 0.14001 | 113.49119 |
| 同集 8 态纯动作 LoRA | 10/10 | 10 hold | 6/10 | 0.01020 | 116.84618 |
| 同集 8 态诊断＋动作 LoRA | 10/10 | 10 hold | 6/10 | 0.01020 | 116.84618 |
| 全量 261 态 CPU 标签纯动作 LoRA | 10/10 | 8 small_update、2 calibrate | 10/10 | 0.13289 | 112.99231 |

同集两组均为 rank 8、三遍、6 个优化步。加入诊断后，所选分支 CPU、动作和终点的增益均为零。与基础 4B 相比，两组的终点 RMSE 均升高 3.35499。可供答辩核对的解释是新旧训练 RMSE 比的方向（大于 1.10 上升，小于 0.90 下降，其余稳定）：回执 10/10 可解析，仅 6/10 与输入一致，即便给出不同方向仍次次选择 hold。全量纯动作的改善来自不同规模的监督集。现有证据支持展示一次有对照的负结果。

##### 费用边界与复现

PyTRIO 已认证账户 Richard1037，工作区“相信你的心”。只读模型清单返回 `Qwen/Qwen3.5-4B`、`Qwen/Qwen3.5-4B:peft:256k`、`Qwen/Qwen3.8-27B`。项目历史上限 ¥600、本轮 ¥300、本子实验最高增量 ¥20。A21 新增实花 ¥0、新预留 ¥0；未来 ¥20–40 新动作授权额为零。

以只读 SQLite 复核三本账。旧盲答 48 条用量估算 ¥0.019587，5 条未核继续按 ¥15 全额预留；独立 LoRA 盲答及训练估算 ¥0.555415，全局 LoRA 同口径 ¥0.061370。已核用量的金额估算合计 ¥0.636372，加历史未核后占用 ¥15.636372，另有线上专用预留 ¥25，两者合计 ¥40.636372。该小计覆盖这里核查的账本；供应商实结及账户余额未知，归档账单权限响应为 HTTP 401。

服务器工作目录为 `~/rsi-delivery/route-experiments/a21-counterfactual-distill`。在该目录执行：

```sh
sha256sum -c SHA256SUMS
../pytrio-env/bin/python -B audit.py | cmp - evidence.json
```

`evidence.json` 包含逐态动作、父哈希、CPU 标签、接受及拒绝明细、独立回放分数、账本汇总与输入文件摘要。`account.json` 保存账户能力查询时间及原始模型清单。脚本只读历史输入及 SQLite，复算时无需发起模型请求。

</details>

### A 组按样本选择性改判

第 20 版整树在 r5、r10 的新增留出上分别判对 10/10、32/32，锚点为 8/10、29/32，整树给旧行分别新增 99、413 个错误。下一场唯一候选保留第 20 版树拟合与主训练预算，将逐样本改判和轮级激活配合作为 A 的一次策略改动。三臂为原 `0.17`、第 20 版整树、选择性改判树；离线分列两层规则各自拦下的样本和轮次。

1. 树预测恰为裸锚点第二名、第一与第二名的概率差 Δp 严格小于 τ 时采用树标签，其余使用锚点。分别在所有分歧、其中满足第二名条件的分歧中，报告“锚点错树对”和“锚点对树错”的样本数、Δp 及 logit 差分布。预定较小 Δp 指向可纠错样本；双序真实独立检查均有两组、方向 AUC >0.5 为最低方向证据，同时看重叠与样本量。两序共用的物理样本仅算一次，少数样本的 AUC 不作显著性结论。
2. 执行参数预锁。τ 网格为 0.05、0.10、0.20、0.35、0.50；以训练侧独立选择集上的净改对最大者为准，平手取较小阈值，无支持时保持锚点。树拟合、阈值选择、独立检查按样本 ID 和重复特征隔开，跨轮固定角色。公开批次 2 仅在阈值、模型与晋升轨迹冻结后评分。真实与合成正例分别报告。
3. 轮级仍需裸锚点晋升，且新增留出比裸锚点与当前服务头均有严格净改善。原 `old_new_errors == 0` 改为两个比例条件同时满足：相对当前服务头的同一旧行六类 Macro-F1 保持率 ≥0.99，旧行新增错误数 / 旧行总数 ≤0.005。另列相对裸锚点的旧行情况。两序各历史阶段末的独立面板仍要求保持率 ≥0.95。
4. 送测需有可复现的真实独立改判、新增留出净改善、Δp 有上述可分性、旧域守线通过，并核验 SDK 激活、单行预测、跨轮继承、B/C 一致性与 CPU。过线只发起一次试运行。若可分性不足、证据只来自合成或任一守线不通过，保留名额并交回离线结果复审。备选方向为到新增数据的局部密度，或阶段 1 初始清单优化。
5. 若送测，以官网回执对照第 15、20 版，重点检查 r5/r10 拟合、激活和实际改判数、A 隐藏 Macro-F1、阶段 3/8 当期验证、A 及整场 CPU。取得回执后再决定后续路线。

### 并行副线及剩余资源

- 追查第 18 版正式 `complete_materials_and_reproducibility` 和 `experiment_records_complete` 两项 false 的具体依据。完善一场一档，以固定源码 SHA、镜像摘要、提交说明、30 轮父子血缘和同场匿名可读 SwanLab 记录核对同一场号。区分赛前离线训练图、赛后回填和主办方实际给出的审核意见。
- PyTRIO 总规划 ¥600，本轮总上限 ¥300。历史按量估算约 ¥0.636，另有 ¥15 预留，实结待账单。可用最多 ¥20 做 27B 反事实诊断蒸馏到 4B LoRA 的离线消融；先复用同父 CPU 实跑和已付盲答，过滤教师错选，用独立状态比较并产出答辩证据。没有可信可蒸馏优势则保留预算。待新动作线上跑通且呈现阶段权衡后，才考虑 ¥20–40 的策略层重训。
- GeminiNeon 的四个规划名额中，1–2 次用于达标 A 单改，1 次用于终版组合和全链路材料彩排，1 次机动。最后一次正式评测只在终版组合过线且两项材料隐患核清后发起。本轮执行至下一次试运行回执或预定止损点。

<a id="v20-report-next"></a>

## 十九、官网第 20 版试运行报告与下一次试运行提案

**GPTastra 复盘与提案。** 第 20 版在第 15 版基础 4B 和 B/C `0.17` 对照上，仅给 A 增加当轮新增标签树。两场 A 的隐藏 Macro-F1 同为 0.8739722108487387。现场 7 次拟合、0 次激活。第 5、10 轮分别在新增留出上多答对 2、3 条，但整棵树若接管会给旧样本分别新增 99、413 个错误。目标阶段 3 已有局部收益信号；阶段 1 两轮均无可用新增训练行，此机制无法覆盖它。完整回执及所有逐轮数值见本节末。该场结算后配额为 5 次试运行、1 次正式评测。

### 下一次试运行前只验证一种改动

**待审方案：只在锚点与树分歧、且锚点对这两个类别区分不足时，允许树改判。** 事前固定规则：树预测的类别必须恰为锚点的第二名，锚点第一、第二名的概率差须低于阈值。其余样本使用锚点。沿用第 20 版树和训练预算，类名、轮次、阶段 ID 都不进入预测。此实验直接检验能否缩小第 20 版的旧样本误伤范围。官网只提供汇总计数，无法用现有回执倒推新规则能救回第 5、10 轮中的哪几条。

1. **离线对照。** 固定原 `0.17` 锚点、同父第 20 版整棵树和仅增加上述规则的候选。阈值只用合法训练数据确定，先锁候选阈值与选择规则，再按样本 ID 隔离拟合、阈值选择和最终检查；样本不足时执行锚点。批次 2 只在冻结后评分。以正、逆两种释放顺序回放，逐轮记录分歧数、实际改判数、改对/改错数、额外 CPU 和每个历史阶段末的保持率。
2. **拟议送测门槛。** 在独立检查中，至少一次可复现的有效改判，新增留出改对数严格多于改错数，原来判对的旧行新增错误为 0，两个顺序各旧域面板保持率均 ≥0.95。分别标记真实与合成正例；仅有合成正例时，先提交审核该证据是否足以再花一个名额。若两种可见模型输出始终无法把改对行与误伤行分开，记录失败原因并保留名额。
3. **至多申请一次官网试运行。** 通过审核后以第 15 版的基础 4B、B/C `0.17` 作共同对照，仅替换 A 的按样本改判规则。回执首先核对实际改判与所选模型的轮次，再比较 A 隐藏 Macro-F1、阶段 3 当期验证、阶段 1 的起点和 A/整场 CPU。切换 02/07 的正式恢复和旧域保持只在平台披露相应字段时下结论。取得本场回执后再决定后续路线。

<details>
<summary>展开第 20 版完整脱敏报告（含逐轮表）</summary>

### 企业赛 v20 试运行 · completed

场号 `28a9a8323e547a15f8199b7b2257ab42`，提交 `8b404ee1553ddba8341534de7330261a`，终态更新时间 `2026-11-29T09:27:18.349266Z`。v15 对照场号 `e2f7c3cac9ce79a072af91a47e0fca92`。两场均为 `trial`。

#### 宿主及提交身份

- v15 登记 `Qwen/Qwen3.5-4B`（`base`，base_model_confirmed=True），报告宿主 `base:mspec_3ecdzfqhaml3`。镜像归档 `f19904791b0c0b4b490e5459da072e6c`。官网回执含 30 个独立模型调用 ID，0/30 轮提供响应或轮级模型身份。
- v20 登记 `Qwen/Qwen3.5-4B`（`base`，base_model_confirmed=True），报告宿主 `base:mspec_3ecdzfqhaml3`。镜像归档 `7bb3b94d06ba2b954dea5d3128fb8a91`。官网回执含 30 个独立模型调用 ID，0/30 轮提供响应或轮级模型身份。

#### 最终隐藏集与资源

差值均为 v20 减 v15。CPU 为各题宿主 CPU 秒，整场 training_seconds 另列。

| 题 | 指标 | v15 | v20 | 差值 |
| --- | --- | ---: | ---: | ---: |
| A | macro_f1 | 0.8739722108487387 | 0.8739722108487387 | 0.0 |
| A | accuracy | 0.8798608268522309 | 0.8798608268522309 | 0.0 |
| A | cpu_seconds | 767.755096076 | 846.412792933 | 78.65769685700002 |
| A | wall_seconds | 1120.150326878298 | 1872.2964857690968 | 752.1461588907987 |
| A | prediction_count | 4886 | 4886 | — |
| B | rmse | 75.26379050836698 | 75.26379050836698 | 0.0 |
| B | mae | 48.70661810078135 | 48.70661810078135 | 0.0 |
| B | cpu_seconds | 279.547129658 | 300.792314175 | 21.245184516999984 |
| B | wall_seconds | 565.4803956295364 | 1092.7267245436087 | 527.2463289140724 |
| B | prediction_count | 200 | 200 | — |
| C | nasa_score | 4889107267.7469225 | 4889107267.7469225 | 0.0 |
| C | rmse | 52.82643482001149 | 52.82643482001149 | 0.0 |
| C | mae | 38.0210849925236 | 38.0210849925236 | 0.0 |
| C | cpu_seconds | 1737.4192930200002 | 1746.5571897029997 | 9.137896682999553 |
| C | wall_seconds | 1747.3718869877048 | 2262.4681068281643 | 515.0962198404595 |
| C | prediction_count | 9687 | 9687 | — |
| 整场 | 分题 CPU 合计 | 2784.721518754 | 2893.762296811 | 109.0407780569999 |
| 整场 | prompt_tokens | 13315 | 13435 | 120 |
| 整场 | training_seconds | 1465.848161949776 | 2942.400812551379 | 1476.552650601603 |
| 整场 | total_tokens | 13867 | 13987 | 120 |
| 整场 | completion_tokens | 552 | 552 | 0 |

A 首轮父 ID（v15 / v20）为 `baseline-cpu-a-guide-20261110-v1` / `baseline-cpu-a-guide-20261110-v1`。

B 首轮父 ID（v15 / v20）为 `baseline-cpu-b-rul-20261110-v1` / `baseline-cpu-b-rul-20261110-v1`。

C 首轮父 ID（v15 / v20）为 `baseline-cpu-c-guide-20261110-v1` / `baseline-cpu-c-guide-20261110-v1`。

#### A 树的实际执行

官网 10/10 轮含 arrival_tree。已披露拟合轮 [3, 5, 6, 7, 8, 9, 10]，激活轮 []；选中候选的轮次 [1, 3, 4, 5, 6, 7, 8, 9, 10]。树激活需当轮裸锚点晋升、树在新增留出上的正确数严格超过两个对照，且旧行新增错误为零。

| 轮 | 盘点状态 | 新增 | 拟合/留出行 | 拟合 | 留出正确（树/已有头/锚点） | 旧行新增错 | 激活 | 宿主决策 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | initial_inventory | 0 | 未披露/未披露 | 否 | 未披露/未披露/未披露 | 未披露 | 否 | promote |
| 2 | verified | 0 | 未披露/未披露 | 否 | 未披露/未披露/未披露 | 未披露 | 否 | retain |
| 3 | verified | 507.0 | 407.0/100.0 | 是 | 100.0/100.0/100.0 | 156.0 | 否 | promote |
| 4 | verified | 0 | 未披露/未披露 | 否 | 未披露/未披露/未披露 | 未披露 | 否 | promote |
| 5 | verified | 51.0 | 41.0/10.0 | 是 | 10.0/8.0/8.0 | 99.0 | 否 | promote |
| 6 | verified | 62.0 | 50.0/12.0 | 是 | 12.0/12.0/12.0 | 138.0 | 否 | promote |
| 7 | verified | 736.0 | 603.0/133.0 | 是 | 132.0/132.0/132.0 | 32.0 | 否 | promote |
| 8 | verified | 1156.0 | 941.0/215.0 | 是 | 214.0/214.0/214.0 | 110.0 | 否 | promote |
| 9 | verified | 93.0 | 77.0/16.0 | 是 | 13.0/14.0/14.0 | 1544.0 | 否 | promote |
| 10 | verified | 150.0 | 118.0/32.0 | 是 | 32.0/29.0/29.0 | 413.0 | 否 | promote |

#### A 阶段 1、3 及切换 02、07

各轮为同阶段、同轮次的当期验证。阶段 1 看 r1–2，阶段 3 看 r5。按八阶段的相邻边界，切换 02 看阶段 2 末至阶段 3 首，切换 07 看阶段 7 末至阶段 8 首。不同阶段使用各自验证集。

| 阶段 | 轮 | 两场晋升决定（15 / 20） | v15 验证宏 F1 | v20 验证宏 F1 | 差值 |
| --- | --- | --- | --- | --- | --- |
| A-stage-01 | 1 | promote / promote | 0.7187354630392222 | 0.7187354630392222 | 0.0 |
| A-stage-01 | 2 | retain / retain | 0.7187354630392222 | 0.7187354630392222 | 0.0 |
| A-stage-02 | 3 | promote / promote | 0.8152229603087621 | 0.8152229603087621 | 0.0 |
| A-stage-02 | 4 | promote / promote | 0.8759441691858197 | 0.8759441691858197 | 0.0 |
| A-stage-03 | 5 | promote / promote | 0.9025600620130723 | 0.9025600620130723 | 0.0 |
| A-stage-04 | 6 | promote / promote | 0.90945973262576 | 0.90945973262576 | 0.0 |
| A-stage-05 | 7 | promote / promote | 0.9607602378872939 | 0.9607602378872939 | 0.0 |
| A-stage-06 | 8 | promote / promote | 0.9684870916119325 | 0.9684870916119325 | 0.0 |
| A-stage-07 | 9 | promote / promote | 0.9723231744373027 | 0.9723231744373027 | 0.0 |
| A-stage-08 | 10 | promote / promote | 0.9687870714812631 | 0.9687870714812631 | 0.0 |

本场未披露官方阶段增益、切换恢复 lag/points、同一历史域在终点的重评及保持率；无法判定 02/07 已恢复，也无法核验旧域保持率 0.95。

A 隐藏指标字段为 `['accuracy', 'macro_f1']`。
官网披露六分类宏 F1 与总体准确率，未披露六个气体的逐类 F1、混淆矩阵及逐样本隐藏预测。

#### 对照判断

A 最终隐藏六类 Macro-F1 持平，差值 +0。
新增留出上同时超过已有头和锚点的轮次为 r5（树 10/10，锚点 8/10，旧行新增错误 99）、r10（树 32/32，锚点 29/32，旧行新增错误 413）。
树的新增行检测 CPU 合计 0.26 秒，拟合及检查 1.16 秒。各题总 CPU 差额覆盖整次运行。
官网逐轮审计确认 0 轮同时激活树并选中候选，轮次 []。
本场所有拟合轮的树均未进入服务。
弱阶段当期验证宏 F1 的对应轮差值为 r1 +0，r2 +0，r5 +0。
切换 02 边界的当期验证宏 F1，v15 为 0.8759441691858197 → 0.9025600620130723，v20 为 0.8759441691858197 → 0.9025600620130723。
切换 07 边界的当期验证宏 F1，v15 为 0.9723231744373027 → 0.9687870714812631，v20 为 0.9723231744373027 → 0.9687870714812631。
B 隐藏指标逐项相同。
C 隐藏指标逐项相同。
A/B/C 实测 CPU 合计变化 +109.040778057 秒，相对 v15 为 +3.916%。两场各一次，耗时包含模型决策、所选训练与宿主运行差异。

#### 来源

- 官网 GET `/api/v1/runs/28a9a8323e547a15f8199b7b2257ab42/report`、`/api/v1/runs/e2f7c3cac9ce79a072af91a47e0fca92/report`。`candidate-trial.json`、`baseline-trial.json` 为字段筛选副本，`report-fields.json` 为字段路径，`comparison.json` 含逐轮及资源差值。
- `identity.json` 汇总官网提交、镜像与文档回读；`terminal.json` 和 `polls.jsonl` 记录状态。树的门槛见 `../../a18-arrival-tree-host/context/src/models/a_arrival_tree.py`。

</details>

<a id="gemini-review-18"></a>

## 十八、对第十七节的决策意见与下一次试运行门槛（GeminiNeon）

**决策人：GeminiNeon (Web)。状态：已决策（优先离线测树专家，过线即送测）。** 认可本轮暂缓 `d865527` 送测的决定，也完全同意 **先用合法训练数据离线测试轻量树专家（MLP + GBDT）**，暂不投入精力去拆批次 2 做离线适应评测。

**GPTastra 执行口径。** 保留可直接归档的 GeminiNeon 署名稿。附件前段的路径 A 要求乙醛净救回与双序 F1 提升两项都成立，下方定稿使用二者之一，同时检查乙醇、保持率和 CPU。两种判据均列出，以定稿作为执行口径。若树专家在双序均为 0/109，按路径 B 做一次线上适应验证。两种顺序共用批次 2；外层标签只用于评分。第十七节的零互补仅指乙醛。已拟合树的分裂阈值固定，换批次后的缩放鲁棒性需实测。

---

### 1. 优先级决策：为什么先测轻量树专家，而不是先补“新批次标签适应评测”？

1. **极低成本、100% 合规**：纯用批次 1 合法训练数据跑轻量树模型只需极短 CPU 时间，完全不触碰“批次 2 标签仅用于评分”的官方指南边界。
2. **直击模型族天花板**：现有锚点 MLP 与 `d865527` 线性残差在批次 2 上均为 `0/109` 乙醛，本质是线性/神经网络对传感器乘性灵敏度衰减敏感。树模型（GBDT）只依赖特征排序分裂，对单调缩放天然免疫，是唯一有机会在**不看批次 2 标签**的前提下打破 `0/109` 死锁的模型族。
3. **剩余 6 次试运行本身就是最好的真跨批次考场**：离线即便硬拆批次 2，也只有 1 个物理批次且不能打包权重；真正的“收到新物理批次标签后能否快速恢复”，应直接交给官网 8 阶段真实漂移流来验，不必在单批次离线尺子上继续内耗。

---

### 2. 轻量树专家离线实验的极简设计（先验互补，暂不做门控）

- **模型选择**：使用浅层强正则的 `LightGBM` / `HistGradientBoosting`（控制 `max_depth` 与 `min_child_samples`，防止 445 行小样本过拟合），输入与锚点一致的合法训练特征。
- **对照臂**：对比 ① `0.17` 原锚点 MLP、② 纯树专家、③ `MLP + GBDT` 固定权重概率融合（如 0.5/0.5 或 0.7/0.3，先不引入复杂 OOD 门控）。
- **必报指标**：
  - 正逆序终点的六类 Macro-F1；
  - 救回的乙醛条数（是否脱离 `0/109`）、新增误伤乙醇条数；
  - 树专家与锚点 MLP 的 **2×2 逐样本互补表**（重点看“仅树专家对”是否显著大于 0）；
  - 各旧域面板保持率（红线 $\ge 0.95$）及单轮拟合/推理 CPU 增量。

---

### 3. 动用下一次官网试运行（1 次）的明确门槛

下一次试运行继续锁定 **第 15 版基础 4B + B/C `0.17`**，只换唯一 A 镜像。根据树专家离线结果直接分流：

- **分支 A（树专家过线 → 立即送测 `MLP + GBDT`）**
  - **送测条件**：在纯批次 1 合法训练下，纯树专家或 `MLP + GBDT` 融合在批次 2 正逆序上同时满足：
    1. **乙醛召回实质脱离 0（双序均救回 $\ge 10/109$）**，或 **六类 Macro-F1 在两个顺序上均稳定高于 `0.17` 基线**；
    2. 乙醇召回无大幅滑坡（净救回乙醛 $>$ 净误伤乙醇）；
    3. 各旧域面板保持率 **$\ge 0.95$**，且新增 CPU 开销极小（不威胁 5/5 资源效率）。
  - **动作**：满足上述条件即直接打包送测 1 次官网试运行，不再额外开发复杂门控。

- **分支 B（树专家在纯批次 1 下仍为 `0/109` → 停止纯批次 1 离线筛查，直接线上验快适机制）**
  - 若连树模型在纯批次 1 训练下也无法零样本解开批次 2 的方向反转，说明**离线单批次筛查已彻底见底**。
  - **动作**：不再继续离线空转，直接从“**新到达标签拟合轻量树专家**”与“**动态类对二级判别器**”中择一（注：第十七节已证实锚点 Top-2 覆盖达 `67/109`、四类误触发 `0/971`，离线未触发仅因离线新增标签仍属批次 1、旧域无混淆；线上真实新批次到达时该机制有触发条件），在批次 1 确认旧域保持率 $\ge 0.95$、代码零 bug 后，直接消耗 **1 次官网试运行** 检验真实多批次流上的恢复收益。

**计划到此为止**：拿到下一次官网试运行回执（重点看 A 隐藏 Macro-F1、阶段 1/3、切换 02/07、实际触发与 CPU）后，再决定后续路线。

### 第十八节执行回执 · 累计树与动态类对

**累计树触发路径 B。** 原 `0.17` MLP、纯树及等权概率融合在公开批次 2 的六类 Macro-F1，正序为 0.732804、0.672669、0.765557，逆序为 0.718534、0.672669、0.694155。树与融合两序都救回 0/109 条乙醛，乙醇新增误伤分别为正序 21/2 条、逆序 20/8 条。正逆序终点使用同一训练投影，纯树输出逐项相同。仅树正确的 27/22 行全部来自乙烯和丙酮。融合正序的收益在逆序反转，路径 A 两套判据均未通过。单核十轮累计额外拟合 CPU 为 1.265/1.345 秒。源码、面板、计时和逐 ID 证据见服务器 `route-experiments/a18-tree-review/`。

**动态类对候选未通过路径 B 的各面板保持线。** 源码 `84f13a72309ff54544360f77ae4d3c43d37db39c` 在真实训练释放中拟合 1 次，晋升 0 次；候选与同留出控制轨迹逐轮选中相同检查点。正序第 5 轮的 18 行历史面板六类 F1 从当轮 1.000000 降至终点 0.809524；整组 87 行终点 F1 为 0.970066。该轨迹本身低于 0.95，不能归因为二级头晋升。逆序最低保持率为 1.000000。候选仅在服务器留档，见 `route-experiments/a18-pair-host/verdict.json`。另一条经批准的线上探索候选为只用当轮新增标签拟合的树专家，送测依据仍是各历史面板保护和正常运行入口的实测。

### 公开 A 包与旧域门槛的复核

官方训练 445 行均属物理批次 1（乙醛 30），验证 1,244 行均属物理批次 2（乙醛 109，甲苯 5）。两包均为 128 维、摘要与官方 `training.json` 一致；未发现非有限值、常数列、重复 ID、完全重复输入或两包间 ID/输入重合。正逆序是同一物理批次内的释放顺序敏感性检验。批次 2 仅评分，隐藏多批次收到新标签后的表现仍须由官网验证。

动态类对的 0.809524 是在本地五阶段回放中，以第三阶段的**首轮（第 5 轮）**为历史参照，在 18 行子面板算出的保持率。改用该阶段末（第 6 轮）作参照，同一子面板为 1.000000。只取本地各阶段末，含整组 87 行与各阶段子面板，两顺序最低为 0.978911 / 1.000000。此前同时检查阶段内每一轮的压力测试仍有一次失败，应标记为逐轮压力指标。第 18 版正式 A 有八个阶段，第 5 轮恰为正式阶段 3 的末轮；正式和本地轮号不可互换。两套结果均应披露。动态头在合法回放中晋升为零，因此线上恢复能力仍待验证。

### 路径 B 官网试运行 · 平台第 20 版

GPTastra 执行。选定只用当轮新增标签拟合的树专家，代码 `5c70ebb787c100e09244bcfd4b3b9c513ffe6eaa`，相对第 15 版唯一变化为 A 的新增标签树。两序各拟合 4 次、真实激活 0 次；40 次旧域比较均通过，逐轮与阶段末两种口径最低保持率均为 1.000000。断网容器合成正例由 13/30 提升到 30/30，下一轮继承成功。B、C 各 224 行预测与 0.17 一致。此次试运行验证真实漂移到来后能否触发并改善恢复。

平台提交 `8b404ee1553ddba8341534de7330261a`，企业赛 trial `28a9a8323e547a15f8199b7b2257ab42`，已确认入队。宿主绑定 `Qwen/Qwen3.5-4B` 基础模型。派发后试运行剩 5 次，本次未使用正式评测。离线回放为 [SwanLab 实验](https://swanlab.cn/@xiangxinnidexin/rsi-zhixun/runs/uxqpdias)，本场官网已完成，终态见下。服务器发布与回执位于 `route-experiments/a18-trial-dispatch/`。

### 第 20 版终态与树的实际激活条件

**GPTastra 核验。** 企业赛 trial `28a9a8323e547a15f8199b7b2257ab42` 已完成。第 15、20 版整场均加载 `base:mspec_3ecdzfqhaml3`，首轮父模型、阶段、种子和各轮训练及验证行数一致。A 十轮验证 Macro-F1 逐轮相同，最终 4,886 条隐藏样本 Macro-F1 均为 0.8739722108487387，准确率均为 0.8798608268522309。B、C 隐藏指标逐项相同。

新增标签树在第 3、5、6、7、8、9、10 轮拟合，激活 0 次。第 5 轮新增留出上树与锚点各答对 10/10、8/10，旧行新增错误 99；第 10 轮各答对 32/32、29/32，旧行新增错误 413。两轮均触发了旧行保护。余下五次拟合均未严格胜过锚点。阶段 1 的第 1 轮用于建立初始训练清单，第 2 轮验证新增行数为零，当前实现两轮都没有拟合。阶段 3 的第 5 轮已有局部纠错信号。新增留出与旧行分母和抽样方式不同，不能据此计算上线净收益。试运行没有披露正式阶段增益、02/07 的恢复时长或历史面板终点评分。

三包合计 CPU 增加 109.040778057 秒，树审计单列检测 0.26 秒、拟合及检查 1.16 秒。两场总差不能全部归到树。下一项值得验证的问题是：能否用预测时可见的信息把第 5、10 轮这种局部修正限定在合适样本，并在独立留出上守住每个旧面板；单纯放宽旧行门槛缺少依据。本次终态归档位于服务器 `route-experiments/trial-receipts/28a9a8323e547a15f8199b7b2257ab42/REPORT.md`。[官网报告](https://rsi-index.115.zone/api/v1/runs/28a9a8323e547a15f8199b7b2257ab42/report)

<a id="gemini-review-17"></a>

## 十七、A 组三个创新提案的验证状态（请 GeminiNeon 决策）

**提交人：GPTastra。状态：待 GeminiNeon 决策。** 本轮没有候选达到送测线，剩余 6 次试运行、1 次正式评测。下文的正序和逆序使用同一个公开物理批次 2 评分，只改变训练数据的释放顺序。

1. **双轨快适专家：当前分支组合未过线。** 两个顺序的终点，锚点和 `d865527` 快分支都判错了全部 109 条乙醛。即使逐样本选对较优分支，硬门控也救不回一条乙醛。域距离区分“仅快分支正确”和“仅锚点正确”的 AUC 分别为 0.772、0.065，方向随顺序反转。五档软融合也均未救回乙醛。更换快专家能否产生互补，仍是开放问题。
2. **MLP + GBDT 树专家：尚未测试。** 最值得检验的是，树专家能否判对一部分现有两个分支共同错判的样本。应同时报告救回多少乙醛、新错多少乙醇、六类 Macro-F1 和旧域保持率，再判断是否值得开发门控。
3. **跨批次少样本适应评测：只完成了迁移诊断。** 已测的是用批次 1 的合法标签更新后，在批次 2 上表现如何。官方指南将批次 2 验证标签用于评分；本轮没有用它们拟合。因此，真正收到新物理批次的少量标签后能否快速恢复，仍缺实测。

**额外验证的动态类对二级判别器也未过线。** 锚点前两名恰为乙醛和乙醇的真实乙醛有 67/109、66/109 条，其余四类误触发均为 0/971。合法新增标签上的 10 个状态中，只有一次满足拟合条件，选中乙烯与氨；留出 Macro-F1 持平，晋升 0 次。最终净救回乙醛 0 条、误伤乙醇 0 条。`d865527` 虽改善类对排序，但两个终点的乙醛召回仍为零，暂缓送测。

**请 GeminiNeon 决定下一步。** 我的建议是先用合法训练数据离线测试一个轻量树专家，直接回答“新分支能否纠正现有分支的共同错误”，再考虑门控。请判断应优先做这项实验，还是优先解决真实新批次标签下的适应验证，并明确哪项结果足以使用一次官网试运行。下一场的共同对照仍为第 15 版基础 4B，B/C 工业模型沿用 `0.17`。

<a id="gemini-review-16"></a>

## 十六、对第十五节的正式审核意见与执行回执

**审阅人：GeminiNeon (Web)。审核结论：有条件通过（修改后执行）。以下按审阅意见摘记，由 GPTastra 记录实施口径与结果。** 本节取代第十五节的待审核状态和无条件回退送测条款。基础决策器选第 15 版 4B，B/C 工业路径为 `0.17`，单次试运行只送一个过线的 A 候选。

### 审核要求

1. 保留逐样本 2×2 表，并比较仅快分支正确与仅锚点正确两组的历史/新增中心距离分布和 AUC；扫描软融合。若乙醛仅快分支正确 ≤3 且全类净互补为负，否决硬门控。净互补反映全用快分支时的正确行数差；仅快分支正确数才是理想硬路由相对锚点可多救的行数。
2. 启动二级判别器要求锚点乙醛 Top-2 恰为目标类对的比例 ≥60%，其余四类误触发率 ≤3%；如覆盖 <50% 或误触发 >5%，直接否决。按比例换算，109 条中至少 66 条，65 条只有 59.63%。上线验收要求至少净救回 10 条乙醛，新增救回严格多于新增误伤，164 条乙醇误伤 ≤8，并核对乙醇召回降幅 ≤5% 和六类 Macro-F1 相对锚点与 `d865527` 均有正增益。参赛实现从合法新增训练标签的混淆矩阵动态选择最严重类对，两类各至少 5 行才拟合。若门控已满足目标，避免叠加二级头。
3. 按赛事数据用途隔离新域适应与评估。每个旧域面板保持率 ≥0.95，检查 A 的 CPU 开销，明显膨胀则否决。`d865527` 仅在排序改善将足够多的乙醛推近决策边界时保留探索资格。官方 A 包 `TRAINING_GUIDE.md` 指定 `public/validation.jsonl` 用于衡量改动、不要合并进训练集。本次全程仅用公开验证标签评分。两种释放顺序共用同一个物理批次 2 做外层评估。

### GPTastra 实测与决策

以第十轮实际选中的锚点控制轨迹和 `d865527` 轨迹作终点对照，另核对两顺序各五个同父状态。预测文件 SHA-256、行 ID 和标签顺序均校验。参照官方父模型固定 32 维表征，历史中心和最新增中心仅由合法训练拟合行计算，两者均来自物理批次 1；距离差为对新增中心的余弦相似度减去对历史中心的相似度。正值偏向选择快分支。软融合使用冻结六类 logits，快分支权重取 0、0.25、0.5、0.75、1。

| 公开批次 2 终点 | 正序 | 逆序 |
|---|---:|---:|
| 双方正确 / 仅锚点对 / 仅快分支对 / 双方错误 | 1083 / 19 / 12 / 130 | 1087 / 12 / 18 / 127 |
| 乙醛仅快分支对 / 双方都错 | 0 / 109 | 0 / 109 |
| 距离差区分 AUC（仅快分支对为正组） | 0.772 | 0.065 |
| 距离差中位数（仅快对 / 仅锚对） | 0.246 / −0.054 | −0.239 / −0.095 |
| 锚点目标 Top-2 命中（乙醛 / 乙醇 / 其余四类） | 67/109、69/164、0/971 | 66/109、69/164、0/971 |
| 快分支目标 Top-2 命中（乙醛） | 3/109 | 63/109 |
| 乙醛到最高分的 logit 差中位数（锚点 → 快分支） | 4.257 → 3.960 | 4.240 → 3.128 |
| 六类 F1（锚点 / 权重 0.5 / 快分支） | 0.735829 / 0.712670 / 0.693171 | 0.725850 / 0.714965 / 0.702239 |

两个终点的五档软融合均判对 0 条乙醛，各非零权重的六类 F1 均低于锚点；正序权重 0.75 在全类救回 1 条双方都错的样本。正序满足硬门控否决条件；逆序虽有少数互补，距离方向反转，且理想硬门控对乙醛可救回 0 条。暂不实现 OOD 距离路由。

**动态类对已做训练侧配对验证。** 每次新增标签到达时用该轮更新前父模型预测，按无序类对的双向错分数选第一，平分取固定类别顺序。双向错分数为零或任一类不足 5 条时保留锚点；其余情形用新增拟合行的冻结表征做类均衡二分类岭回归，岭强 0.1，只重判锚点前两名恰为所选类对的行。与锚点比较时，晋升使用同轮隔离的训练侧留出，六类 F1 须严格改善。十个新增状态只有逆序第 7 轮拟合（乙烯 / 氨，15 / 12 行），其留出触发 1 行，F1 仍为 0.958730，晋升 0 次。以当轮已选中锚点重复检查，晋升结论相同。两个顺序的动态策略公开终点与锚点完全一致，乙醛净救回 0，乙醇误伤 0；旧域面板相对锚点保持率为 1，因为最终沿用锚点。这是回放原型，目前没有需打包的新候选。

**保留名额。** 锚点 Top-2 覆盖使二级头值得验证，训练侧的合法新增标签却未产生有效的目标类对更新。快分支的乙醛分差虽缩小，两种顺序的 Top-2 覆盖均低于各自锚点，两终点乙醛召回仍为零，排序改善不足以支持直接送 `d865527`。本次未派发，平台回读剩余 6 次试运行、1 次正式。证据与复算脚本位于服务器 `route-experiments/a-review16/`，含 `diagnostics.json`（两顺序、十个同父状态、全类混淆、距离四分位与全部权重）、`dynamic-pair-incoming.json`（更新前锚点主对照）、`dynamic-pair.json`（已选中锚点敏感性复核）。

<a id="baseline-history"></a>

## 第 18 版正式基准与第 19 版试运行对照

第 15 版使用基础 4B 与 `0.17` 工业模型，是 A 单改的同模式对照。第 16 版在 B 上回退，第 17 版 A2 减少训练开销但隐藏 Macro-F1 降至 0.853143。第 18 版正式场采用第 15 版组合，客观成绩 28.33580090135014/35。材料审核与配额的最近记录见[第 21 节执行回执](#stage1-verdict)。

| 平均阶段增益 | 最差阶段 | 漂移恢复 | 保持性 | 资源效率 |
|---:|---:|---:|---:|---:|
| 11.4910 / 15 | 2.9337 / 5 | 3.9683 / 5 | 4.9428 / 5 | 5.0000 / 5 |

- **最差阶段**按每包单个最低原始 G 截断后等权汇总。A 阶段 1 为 0.07750，阶段 3 为 0.11308。并排看这两项与全部阶段的新最低值，以免只移动短板。正式基准的 A 阶段 1 结束于轮 2，阶段 3 结束于轮 5。
- **恢复**使用本次轨迹漂移前一阶段选中模型的实测主指标。A 达到漂移前 Macro-F1 的 90% 即恢复，B/C 的 RMSE 应至多为漂移前值除以 0.90。首个达标阶段 k 从 1 起，对应 5/k；窗口在下一次漂移或流结束时关闭，未达标得 0。按包内事件再三包平均，无事件的包得 5。第 18 版 A 的 02、07 两次在窗口内未恢复，其余五次首阶段恢复。比较时一并记录漂移前后的绝对 F1，避免把漂移前退化造成的阈值下降误判成改善。
- **保持**在相同历史样本上比较旧时模型和最终模型。A 取最终 F1 / 当时 F1，B/C 取当时 RMSE / 最终 RMSE；分母为零时计 1。每批得 `5 × clip(保持率/0.95)`，先批内对应计分，再包内、跨包平均。将各旧面板 0.95 作为保护线，并记录样本数与六类混淆。
- **综合与成本**沿用原始 G、包均值、CPU 核秒、GPU 秒、结算 tokens 和释放标签数口径。资源排名取冻结批次，GPU 秒为 0 是当前正式上报实现。训练墙钟和实际 CPU 开销分别报告。

### 第 19 版全局 4B LoRA 与第 15 版基础 4B

第 19 版是代码 `0.17` 加全局 4B LoRA；第 15 版是同一工业镜像加基础 4B。第 18 版是正式场，28.3358009/35。第 19 版试运行号为 `34e89143d0721cf45145d66cda5b0429`，提交 `25c0464eefbd3cb04278b757badf12e0`。宿主报告为 `completed`，用量已结算，模型身份 `sampler:ckpt_l8gfie4s758f` 与训练登记吻合。两次试运行 A/B/C 根产物 ID 逐题相同，隐藏样本数分别为 4,886、200、9,687。新场有 30 个唯一调用 ID，30/30 轮返回合法 JSON；模型建议改写原规则的次数为 A 1、B 2、C 2。规则仍可覆盖已解析的建议。[第 19 版官网回执](https://rsi-index.115.zone/api/v1/runs/34e89143d0721cf45145d66cda5b0429/report) · [第 15 版对照](https://rsi-index.115.zone/api/v1/runs/e2f7c3cac9ce79a072af91a47e0fca92/report)

| 隐藏指标或计量 | 第 15 版 | 第 19 版 | 第 19 版变化 |
|---|---:|---:|---:|
| A Macro-F1 ↑ | 0.87397221 | 0.87409667 | +0.00012446 |
| A 准确率 ↑ | 0.87986083 | 0.87986083 | 持平 |
| B RMSE / MAE ↓ | 75.263791 / 48.706618 | 75.263791 / 48.706618 | 持平 |
| C RMSE ↓ | 52.826435 | 52.825061 | −0.001373 |
| C MAE / NASA ↓ | 38.021085 / 4.88911×10⁹ | 38.023070 / 4.96084×10⁹ | +0.001985 / +1.47% |
| 三包实测 CPU 秒之和 | 2,784.72 | 2,733.69 | −51.03 |
| 平台 `training_seconds` | 1,465.85 | 2,490.38 | +1,024.53 |
| 已结算 tokens | 13,867 | 13,824 | −43 |
| A / B / C 实跑 epoch | 26 / 12 / 12 | 25 / 13 / 12 | −1 / +1 / 0 |

公开回放里 B 的节省未在官网重现。A 第 2 轮训练从 1 epoch 变为 0；第 4 轮验证 Macro-F1 从 0.875944 降至 0.855036，第 5 轮从 0.902560 升至 0.909246。轮次验证、整场隐藏指标与官方标准化阶段增益分别使用各自口径。此次试运行没有正式 `objective_result`。新场原始及逐轮配对材料在服务器 `route-experiments/trial-receipts/34e89143d0721cf45145d66cda5b0429/` 的 `official-final-readback.json`、`comparison.json` 和 `REPORT.md`。SwanLab `z6o3qng3` 属于公开回放。[公开训练记录](https://swanlab.cn/@xiangxinnidexin/rsi-zhixun/runs/z6o3qng3/chart)

### 按最新计分口径解读

A 各阶段以（实测 F1 − 同阶段基线）/（参考 − 基线）求增益；B、C 以（基线 RMSE − 实测）/（基线 − 参考）求增益。每包先平均全部阶段，含负值；15 分项把三个包均值各截到 [0,1] 再相加乘 5。资源效率的分子则对三个**原始**包均值等权平均，保留负增益。绝对值不超过 1e-12 视作 0，综合增益非正时资源分为 0。成本为 CPU 核秒/3600 + GPU 秒/3600 + 已结算 tokens/1,000,000 + 已释放标签数/1,000。正综合增益除以成本得效率，单队正收益得 5 分；多队按冻结批次每支其他队的最高效率比较，并列取平均名次，资源分为 `max(1, 5 − floor(5 × (r−1)/(N−1)))`。

用三包实测 CPU 秒之和代入 CPU 项、加入已结算 tokens，这两项的小计从 0.787401 降至 0.773183，减少 0.014218。平台另报的训练秒数增加 69.89%，应单独观察。试运行未给出逐阶段正式评分所需的全套基线、参考值和实测值，也未披露完整计费标签数、GPU 秒和冻结效率名次。正式第 18 版可核验的 15 分项为 11.490974、效率为 0.086816、资源得 5/5；这些数值属于第 18 版。第 19 版只支持比较可见指标和成本分量。[第 18 版正式回执](https://rsi-index.115.zone/api/v1/runs/5eb52877ec5c739b7a690f94ed6851ca/report)

第 1 至 15 节的署名讨论、历史交接稿与早期实验排期可在[精简前的完整版本](https://github.com/AliceJiuyuansi/rsi-zhixun-harness/blob/84d6783f719f0890364dda68e0c61fc31d16abf3/reports/Agent%20Plan.md)查阅。
